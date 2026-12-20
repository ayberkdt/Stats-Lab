"""Reduced-space adjoint gradients for state-constrained problems.

Experimental. For a state equation ``R(u, m) = 0`` (state ``u``, control or
parameter ``m``) and a goal ``Q(u, m)``, the reduced functional is
``J(m) = Q(u(m), m)``. One state solve gives ``J``; one adjoint solve
``R_u' p = -Q_u`` gives the whole gradient ``Q_m + R_m' p``, whatever the
number of parameters [EQ-INV-REDUCED-001]. The classes here are adapters over
callbacks and over modules that already exist, not a new operator protocol:

* :class:`ResidualModel` bundles the residual, the solves and products with
  the state Jacobian ``R_u`` and the products with the parameter Jacobian
  ``R_m``. :func:`affine_residual_model` builds one for ``A u = B m + c`` from
  dense rows or :class:`uncertis.numerics.linalg.LinearOperator` objects (a
  :class:`~uncertis.inverse.TridiagonalFactorization` or any object with
  ``solve`` and ``solve_transpose`` serves as the factorization).
* :class:`ReducedFunctional` solves the state equation (a user solver or a
  damped Newton iteration on ``solve``), verifies the residual of what the
  solver returned, and returns the value, the adjoint, the gradient, the
  state residual and the adjoint residual with separate counts of state and
  adjoint solves. A state is accepted when its residual is small against a
  backward-error scale (the model's ``residual_scale`` callback, or the
  residual at the starting guess). Its one-entry cache is keyed on the type
  and value of each parameter (floats by their bit pattern, so ``0.0`` and
  ``-0.0`` differ, and so do ``0.5`` and ``Fraction(1, 2)``) and on a model
  version the caller can bump, so a state is never reused for another ``m``
  [EQ-INV-REDUCED-002].
* :class:`ForwardMapFunctional` wraps a forward model with ``value`` and
  ``vjp`` (for example :class:`~uncertis.inverse.EllipticDiffusion1D`) into a
  least-squares functional with the same interface.
* :class:`Rk4ReducedFunctional` wraps
  :func:`uncertis.numerics.rk4_adjoint_gradient`, the exact gradient of the
  discrete objective of the fixed-step RK4 flow.
* :func:`taylor_test` checks any of them: the remainder
  ``|J(m + h dm) - J(m) - h g'dm|`` has slope two in ``h`` over a window that
  is reported; a gradient is declared exact only where the change of ``J`` is
  resolved above rounding, otherwise the outcome is ``"unresolved"``
  [EQ-INV-REDUCED-003].

Numbers are passed through unchanged by :class:`ReducedFunctional` (a user
solver, the built-in Newton iteration, the adjoint and the products): with
callbacks that use ``fractions.Fraction`` the state, the value and the
gradient are exact ``Fraction`` objects. The Newton start is the integer zero
and its damping a division by a power of two; the tolerances are floats and
enter only comparisons. :class:`ForwardMapFunctional` and
:class:`Rk4ReducedFunctional` work in ``float``. The discrete adjoint is the
transpose of the discrete residual that the callbacks implement, including
boundary treatment and quadrature weights; it is not the discretization of a
continuous adjoint equation and the two can differ.

Status and limits
    * Inexact state or adjoint solves change the gradient. Both residuals are
      reported and compared with a tolerance; no bound on the gradient error
      is claimed (it needs a stability constant of ``R_u``).
    * The state residual of a backward-stable solve is of the size
      ``eps |R_u| |u|``, not ``eps |R(u_start, m)|``. Without a
      ``residual_scale`` callback the acceptance test uses the second and
      then refuses exact solves of badly scaled systems (fine meshes);
      :func:`affine_residual_model` supplies ``|A||u| + |B||m| + |c|``.
    * :meth:`ReducedFunctional.directional_derivative` shares ``state_solve``
      and the hand-coded ``R_m`` products with the gradient. It is a
      consistency check of the transposed against the plain callbacks, not an
      independent derivative; its own solve is verified by a residual.
    * The ``adjoint`` field has the sign and meaning of its method: ``p`` with
      ``R_u' p = -Q_u`` for ``"reduced_adjoint"``, ``lambda_0 = +dQ/dx_0``
      for ``"rk4_adjoint"``, ``+W'W (G - y)`` for ``"forward_map_vjp"``.
    * A mesh, model or data change behind the callbacks is invisible to the
      cache: set :attr:`ReducedFunctional.model_version` or call
      :meth:`ReducedFunctional.invalidate`.
    * ``Rk4ReducedFunctional`` differentiates the fixed step schedule only;
      adaptive steps, events and resets are not covered.

References:
    [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002], [EQ-INV-REDUCED-003],
    [REF-GRIEWANK-WALTHER-2008, Chapter 3] (classical, not read here).

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.inverse.forward.elliptic import adjoint_gradient
from uncertis.numerics import rk4_adjoint_gradient

Number = Any
"""A real number; ``float`` or an exact type such as ``fractions.Fraction``."""

Vec = tuple[Number, ...]
Rows = Sequence[Sequence[Number]]

_EPS = 2.0**-52
_BACKTRACKS = 12


class SingularStateError(ArithmeticError):
    """Signal that a solve with the state Jacobian ``R_u`` found it singular.

    A ``state_solve`` or ``solve_state`` callback raises this (or any other
    ``ArithmeticError``, such as ``ZeroDivisionError``) to say that the
    Jacobian is singular; the functional then reports ``"singular"``. Other
    exceptions, ``ValueError`` and ``TypeError`` included, are programming or
    input errors and propagate unchanged.

    References:
        [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

    """


class StateSolveError(RuntimeError):
    """The state equation was not solved to the stated tolerance.

    Attributes:
        result: The :class:`StateSolveResult` that was refused.

    References:
        [EQ-INV-REDUCED-002].

    """

    @_equation("EQ-INV-REDUCED-002")
    def __init__(self, message: str, result: StateSolveResult) -> None:
        """Store the message and the refused result.

        Args:
            message: Human-readable reason.
            result: The state-solve result.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        super().__init__(message)
        self.result = result


@dataclass(frozen=True, slots=True)
class StateSolveResult:
    """Outcome of one solve of ``R(u, m) = 0``.

    Attributes:
        state: The last iterate ``u`` (also when it did not converge).
        residual_norm: ``|R(u, m)|_inf`` recomputed after the solve.
        residual_scale: The scale of the acceptance test
            ``residual_norm <= tolerance * residual_scale`` (or
            ``residual_norm == 0``): the model's ``residual_scale(u, m)`` at
            the returned state when the model has one, else
            ``|R(u_start, m)|_inf`` at the starting guess.
        tolerance: The relative tolerance used.
        iterations: Nonlinear iterations (``0`` for a user solver that does
            not report them).
        linear_solves: Solves with ``R_u`` made by the Newton iteration (``0``
            when a user solver ran).
        status: ``"converged"``, ``"max_iterations"``, ``"stagnation"``,
            ``"nonfinite"`` or ``"singular"``.
        converged: ``True`` exactly when ``status == "converged"``.
        stop_reason: Short sentence for ``status``.

    References:
        [EQ-INV-REDUCED-002].

    """

    state: Vec
    residual_norm: Number
    residual_scale: Number
    tolerance: float
    iterations: int
    linear_solves: int
    status: str
    converged: bool
    stop_reason: str


@dataclass(frozen=True, slots=True)
class ReducedFunctionalCounts:
    """Work counters of a reduced functional.

    Attributes:
        state_solves: Nonlinear state solves performed (cache misses).
        state_linear_solves: Solves with ``R_u`` by the built-in Newton
            iteration and by tangent solves.
        adjoint_solves: Solves with ``R_u'``.
        tangent_solves: Tangent (forward) derivative solves.
        residual_evaluations: Calls of the residual.
        objective_evaluations: Calls of the goal value.
        gradient_evaluations: Calls of the goal gradients.
        cache_hits: Requests answered from the cache.
        cache_misses: Requests that needed a state solve.

    References:
        [EQ-INV-REDUCED-002].

    """

    state_solves: int = 0
    state_linear_solves: int = 0
    adjoint_solves: int = 0
    tangent_solves: int = 0
    residual_evaluations: int = 0
    objective_evaluations: int = 0
    gradient_evaluations: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


@dataclass(frozen=True, slots=True)
class ReducedGradient:
    """Value, gradient and diagnostics at one parameter vector.

    Attributes:
        parameters: The parameter vector ``m``.
        value: ``J(m)``.
        gradient: ``dJ/dm``.
        adjoint: The adjoint ``p`` with ``R_u' p = -Q_u`` for
            ``"reduced_adjoint"``; the initial adjoint ``lambda_0 = +dQ/dx_0``
            for ``"rk4_adjoint"``; the weighted residual ``+W'W (G - y)`` for
            ``"forward_map_vjp"``. The sign therefore depends on ``method``
            (``p = -lambda`` in the convention ``R_u' lambda = Q_u``).
        state: The state ``u(m)`` (final state for the RK4 wrapper, the
            predicted observations for the forward-map wrapper).
        state_residual_norm: ``|R(u, m)|_inf``, or ``None`` where there is
            no residual to evaluate (explicit scheme, forward map).
        adjoint_residual_norm: ``|R_u' p + Q_u|_inf`` recomputed from the
            product with ``R_u'``, or ``None`` where it cannot be formed.
        adjoint_residual: That norm divided by
            ``max(|R_u' p|_inf, |Q_u|_inf)`` (the norm itself when both are
            zero), or ``None``.
        status: ``"converged"`` or the refusal reason (``"stagnation"`` when
            the adjoint residual exceeds its tolerance).
        converged: ``True`` exactly when ``status == "converged"``.
        cache_hit: Whether the state (or the whole record) came from the
            cache; ``True`` on a repeated :meth:`ReducedFunctional.gradient`
            call, which returns the stored record with this field and
            ``counts`` refreshed.
        counts: Counters when this record was returned.
        method: ``"reduced_adjoint"``, ``"rk4_adjoint"`` or
            ``"forward_map_vjp"``.

    References:
        [EQ-INV-REDUCED-001].

    """

    parameters: Vec
    value: Number
    gradient: Vec
    adjoint: Vec
    state: Vec
    state_residual_norm: Number | None
    adjoint_residual_norm: Number | None
    adjoint_residual: Number | None
    status: str
    converged: bool
    cache_hit: bool
    counts: ReducedFunctionalCounts
    method: str = "reduced_adjoint"


@dataclass(frozen=True, slots=True)
class DirectionalDerivative:
    """Directional derivative by the tangent route, with its own residual.

    The tangent ``du`` solves ``R_u du = -R_m dm``; ``value`` is
    ``Q_u'du + Q_m'dm``. The tangent solve is checked by the residual
    ``R_u du + R_m dm`` formed with ``state_product`` and
    ``parameter_product``. This route shares ``state_solve`` and the
    hand-coded ``R_m`` products with the gradient, so agreement with
    ``g'dm`` is a consistency check of the transposed against the plain
    callbacks, not an independent derivative.

    Attributes:
        parameters: The parameter vector ``m``.
        direction: ``dm``.
        value: ``dJ(m)[dm]`` (``nan`` when the tangent solve is singular).
        tangent: ``du`` (zeros when singular).
        tangent_residual_norm: ``|R_u du + R_m dm|_inf``, or ``None``.
        tangent_residual: That norm divided by
            ``max(|R_u du|_inf, |R_m dm|_inf)`` (the norm itself when both
            are zero), or ``None``.
        status: ``"converged"`` or the refusal reason (``"stagnation"`` when
            the tangent residual exceeds ``adjoint_tolerance``).
        converged: ``True`` exactly when ``status == "converged"``.

    References:
        [EQ-INV-REDUCED-001].

    """

    parameters: Vec
    direction: Vec
    value: Number
    tangent: Vec
    tangent_residual_norm: Number | None
    tangent_residual: Number | None
    status: str
    converged: bool


@dataclass(frozen=True, slots=True)
class ResidualModel:
    """State equation ``R(u, m) = 0`` with its derivative products.

    All callbacks receive and return plain sequences. ``state_solve(u, m,
    rhs, transpose)`` returns ``R_u^-1 rhs`` (``R_u'^-1 rhs`` when
    ``transpose`` is true); it may factorize inside or reuse a factorization
    it keeps. A callback that finds ``R_u`` singular raises
    :class:`SingularStateError` (or another ``ArithmeticError``); the
    functional reports ``"singular"`` instead of a number. Any other
    exception, ``ValueError`` included, propagates.

    Attributes:
        state_size: Number of state unknowns.
        parameter_size: Number of parameters.
        residual: ``R(u, m)`` (length ``state_size``).
        state_solve: ``(u, m, rhs, transpose) -> R_u^-1 rhs`` or the
            transpose solve.
        state_product: ``(u, m, v, transpose) -> R_u v`` or ``R_u' v``;
            used for the adjoint residual and for the residual of the
            tangent solve, so the solves are never judged by themselves.
        parameter_transpose_product: ``(u, m, p) -> R_m' p`` (length
            ``parameter_size``).
        parameter_product: Optional ``(u, m, dm) -> R_m dm``; needed only
            for :meth:`ReducedFunctional.directional_derivative`.
        solve_state: Optional ``(m, start) -> state`` or a
            :class:`StateSolveResult`; the built-in Newton iteration runs
            when it is ``None``.
        initial_state: Starting guess (the integer zero vector when
            ``None``). The starting guess is the same for every ``m``, so a
            result never depends on the order of earlier calls. Without a
            ``residual_scale`` the residual there must be finite.
        residual_scale: Optional ``(u, m) -> s`` with ``s >= 0``: the size of
            the terms of ``R(u, m)``, for example ``| |A||u| + |B||m| + |c|
            |_inf`` for ``A u - B m - c``. The state is accepted when
            ``|R|_inf <= state_tolerance * s``, a normwise backward error,
            which a backward-stable solve meets however fine the mesh is.
            Without it the scale is ``|R(u_start, m)|_inf``.
        name: Label for messages.

    References:
        [EQ-INV-REDUCED-001].

    """

    state_size: int
    parameter_size: int
    residual: Callable[[Vec, Vec], Sequence[Number]]
    state_solve: Callable[[Vec, Vec, Sequence[Number], bool], Sequence[Number]]
    state_product: Callable[[Vec, Vec, Sequence[Number], bool], Sequence[Number]]
    parameter_transpose_product: Callable[
        [Vec, Vec, Sequence[Number]], Sequence[Number]
    ]
    parameter_product: (
        Callable[[Vec, Vec, Sequence[Number]], Sequence[Number]] | None
    ) = None
    solve_state: Callable[[Vec, Vec], Any] | None = None
    initial_state: Sequence[Number] | None = None
    residual_scale: Callable[[Vec, Vec], Number] | None = None
    name: str = "residual model"


@dataclass(frozen=True, slots=True)
class StateObjective:
    """Goal ``Q(u, m)`` with its partial gradients.

    Attributes:
        value: ``Q(u, m)``.
        state_gradient: ``Q_u(u, m)`` (length ``state_size``).
        parameter_gradient: ``Q_m(u, m)`` (length ``parameter_size``), or
            ``None`` when ``Q`` does not depend on ``m`` directly.
        parameter_size: Length of ``m`` that the goal expects, or ``None``;
            checked against the model by :class:`ReducedFunctional`.

    References:
        [EQ-INV-REDUCED-001].

    """

    value: Callable[[Vec, Vec], Number]
    state_gradient: Callable[[Vec, Vec], Sequence[Number]]
    parameter_gradient: Callable[[Vec, Vec], Sequence[Number]] | None = None
    parameter_size: int | None = None


@dataclass(frozen=True, slots=True)
class TaylorTestResult:
    """Remainders of a first-order Taylor test and the window that passed.

    Attributes:
        steps: The steps ``h_j = step 2^-j``.
        zeroth: ``|J(m + h dm) - J(m)|`` per step.
        first: ``|J(m + h dm) - J(m) - h g'dm|`` per step.
        floors: Rounding floors ``64 eps (|J_h| + |J| + h |g'dm|)`` per step.
        slopes: ``log2(first_j / first_(j+1))``; ``nan`` where a remainder is
            at or below its floor.
        window: ``(h_largest, h_smallest)`` of the longest run of steps
            whose consecutive slopes are within ``tolerance`` of two, or
            ``None``.
        window_points: Number of steps in that run.
        slope: Mean slope over the run, or ``nan`` without a run.
        directional_derivative: ``g'dm``.
        exact: ``True`` when every first-order remainder is at or below its
            floor while every zeroth-order change ``|J(m + h dm) - J(m)|`` is
            above it: the goal is affine along the direction to rounding and
            the change is large enough to show that the slope ``g'dm`` is
            right.
        tolerance: Allowed deviation of a slope from two.
        outcome: ``"exact"``, ``"slope_two"`` (a window of at least
            ``min_points`` steps), ``"unresolved"`` (every remainder is at or
            below its floor but the change of ``J`` is not resolved, so a
            wrong gradient would pass unseen), ``"failed"`` or ``"refused"``
            (the gradient record is not converged).
        gradient_converged: The ``converged`` flag of the gradient record
            (``True`` when the record has none).
        passed: ``outcome`` is ``"exact"`` or ``"slope_two"``.

    References:
        [EQ-INV-REDUCED-003].

    """

    steps: tuple[float, ...]
    zeroth: tuple[float, ...]
    first: tuple[float, ...]
    floors: tuple[float, ...]
    slopes: tuple[float, ...]
    window: tuple[float, float] | None
    window_points: int
    slope: float
    directional_derivative: float
    exact: bool
    tolerance: float
    outcome: str
    gradient_converged: bool
    passed: bool


class _Differentiable(Protocol):
    """Structural type accepted by :func:`taylor_test`."""

    @_equation("EQ-INV-REDUCED-003")
    def value(self, m: Sequence[Number]) -> Number:
        """Return ``J(m)``.

        References:
            [EQ-INV-REDUCED-003].

        """
        ...

    @_equation("EQ-INV-REDUCED-003")
    def gradient(self, m: Sequence[Number]) -> ReducedGradient:
        """Return the gradient record at ``m``.

        References:
            [EQ-INV-REDUCED-003].

        """
        ...


# ---------------------------------------------------------------------------
# Small helpers (generic over float and Fraction)
# ---------------------------------------------------------------------------


@_equation("EQ-INV-REDUCED-002")
def _check_vector(name: str, values: Sequence[Number], size: int) -> Vec:
    """Return ``values`` as a tuple after checking length and finiteness.

    Args:
        name: Argument name for messages.
        values: Candidate sequence of real numbers.
        size: Required length.

    Returns:
        The entries, unchanged (no conversion to ``float``).

    Raises:
        TypeError: If ``values`` is not a sequence of real numbers.
        ValueError: If the length is wrong or an entry is not finite.

    References:
        [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    if len(values) != size:
        raise ValueError(f"{name} must have length {size}, got {len(values)}")
    out = []
    for v in values:
        if isinstance(v, bool) or not hasattr(v, "__float__"):
            raise TypeError(f"{name} must hold real numbers, got {v!r}")
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite")
        out.append(v)
    return tuple(out)


@_equation("EQ-INV-REDUCED-002")
def _sup(values: Sequence[Number]) -> Number:
    """Return ``max |v_i|`` (zero for an empty sequence).

    References:
        [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

    """
    return max((abs(v) for v in values), default=0)


@_equation("EQ-INV-REDUCED-002")
def _finite(values: Sequence[Number]) -> bool:
    """Return whether every entry is a finite real number.

    References:
        [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

    """
    return all(math.isfinite(v) for v in values)


@_equation("EQ-INV-REDUCED-001")
def _dot(a: Sequence[Number], b: Sequence[Number]) -> Number:
    """Return ``a'b`` without leaving the number type of the entries.

    References:
        [EQ-INV-REDUCED-001].

    """
    total: Number = 0
    for x, y in zip(a, b, strict=True):
        total = total + x * y
    return total


class _DenseLU:
    """LU factorization with row pivoting of a small dense matrix (internal).

    The arithmetic is plain Python, so ``Fraction`` entries give exact
    solves. A float matrix is refused as singular when a pivot is at most
    ``1e-14`` times the largest entry of its own (original) row, so a badly
    scaled but well-posed matrix such as ``diag(1, 1e-15)`` is solved; an
    exact matrix is refused only at a zero pivot.

    References:
        [EQ-INV-REDUCED-001].

    """

    @_equation("EQ-INV-REDUCED-001")
    def __init__(self, rows: Rows) -> None:
        """Factorize ``rows``.

        Args:
            rows: Square matrix as a sequence of rows.

        Raises:
            ValueError: If the matrix is not square or has no entry.
            ZeroDivisionError: If it is singular.

        References:
            [EQ-INV-REDUCED-001]. Gaussian elimination, classical.

        """
        a = [list(r) for r in rows]
        n = len(a)
        if n == 0 or any(len(r) != n for r in a):
            raise ValueError("a dense state matrix must be square and non-empty")
        inexact = any(isinstance(v, float) for r in a for v in r)
        floors = [1e-14 * float(_sup(r)) if inexact else 0 for r in a]
        perm = list(range(n))
        for k in range(n):
            pivot_row = max(range(k, n), key=lambda i: abs(a[i][k]))
            if abs(a[pivot_row][k]) <= floors[pivot_row]:
                raise ZeroDivisionError("the state matrix is singular")
            if pivot_row != k:
                a[k], a[pivot_row] = a[pivot_row], a[k]
                perm[k], perm[pivot_row] = perm[pivot_row], perm[k]
                floors[k], floors[pivot_row] = floors[pivot_row], floors[k]
            for i in range(k + 1, n):
                a[i][k] = a[i][k] / a[k][k]
                factor = a[i][k]
                for j in range(k + 1, n):
                    a[i][j] = a[i][j] - factor * a[k][j]
        self._lu = a
        self._perm = perm
        self.order = n

    @_equation("EQ-INV-REDUCED-001")
    def solve(self, rhs: Sequence[Number]) -> list[Number]:
        """Solve ``A x = rhs``.

        Args:
            rhs: Right-hand side of length ``n``.

        Returns:
            The solution.

        References:
            [EQ-INV-REDUCED-001].

        """
        n, a = self.order, self._lu
        z = [rhs[self._perm[i]] for i in range(n)]
        for i in range(n):
            for j in range(i):
                z[i] = z[i] - a[i][j] * z[j]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n):
                z[i] = z[i] - a[i][j] * z[j]
            z[i] = z[i] / a[i][i]
        return z

    @_equation("EQ-INV-REDUCED-001")
    def solve_transpose(self, rhs: Sequence[Number]) -> list[Number]:
        """Solve ``A' x = rhs`` with the same factors.

        Args:
            rhs: Right-hand side of length ``n``.

        Returns:
            The solution.

        References:
            [EQ-INV-REDUCED-001].

        """
        n, a = self.order, self._lu
        z = list(rhs)
        for i in range(n):
            for j in range(i):
                z[i] = z[i] - a[j][i] * z[j]
            z[i] = z[i] / a[i][i]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n):
                z[i] = z[i] - a[j][i] * z[j]
        x: list[Number] = [0] * n
        for i in range(n):
            x[self._perm[i]] = z[i]
        return x


class _RowsOperator:
    """Dense rows with ``matvec`` and ``rmatvec`` (internal).

    References:
        [EQ-LINALG-OP-001].

    """

    @_equation("EQ-LINALG-OP-001")
    def __init__(self, rows: Rows) -> None:
        """Store the rows.

        Args:
            rows: Rectangular matrix as a sequence of rows.

        Raises:
            ValueError: If the rows are empty or ragged.

        References:
            [EQ-LINALG-OP-001]. No mathematical equation is evaluated.

        """
        self.rows = [tuple(r) for r in rows]
        if not self.rows or not self.rows[0]:
            raise ValueError("a matrix needs at least one row and one column")
        width = len(self.rows[0])
        if any(len(r) != width for r in self.rows):
            raise ValueError("the rows of a matrix must have equal length")
        self.shape = (len(self.rows), width)

    @_equation("EQ-LINALG-OP-001")
    def matvec(self, vector: Sequence[Number]) -> Sequence[Number]:
        """Return ``A x``.

        References:
            [EQ-LINALG-OP-001].

        """
        return [_dot(r, vector) for r in self.rows]

    @_equation("EQ-LINALG-OP-001")
    def rmatvec(self, vector: Sequence[Number]) -> Sequence[Number]:
        """Return ``A' y``.

        References:
            [EQ-LINALG-OP-001].

        """
        out: list[Number] = []
        for j in range(self.shape[1]):
            total: Number = 0
            for i, r in enumerate(self.rows):
                total = total + r[j] * vector[i]
            out.append(total)
        return out


@_equation("EQ-LINALG-OP-001")
def _operator(value: Any) -> Any:
    """Return an object with ``shape``, ``matvec`` and ``rmatvec``.

    References:
        [EQ-LINALG-OP-001]. No mathematical equation is evaluated.

    """
    if hasattr(value, "matvec") and hasattr(value, "rmatvec"):
        return value
    return _RowsOperator(value)


@_equation("EQ-INV-REDUCED-002")
def _term_sizes(op: Any, absolute: Any, vector: Sequence[Number]) -> list[Number]:
    """Return ``|M||v|``, or ``|M v|`` without the entrywise ``|M|``.

    References:
        [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

    """
    if absolute is not None:
        return list(absolute.matvec([abs(x) for x in vector]))
    if isinstance(op, _RowsOperator):
        mags = [abs(v) for v in vector]
        return [_dot([abs(x) for x in row], mags) for row in op.rows]
    return [abs(x) for x in op.matvec(vector)]


@_equation("EQ-INV-REDUCED-001")
@_equation("EQ-LINALG-OP-001")
@_scientific_method(
    "uncertis.affine_residual_model", operation="inverse.reduced.build_residual_model"
)
def affine_residual_model(
    a: Any,
    b: Any,
    *,
    constant: Sequence[Number] | None = None,
    solver: Any = None,
    absolute_a: Any = None,
    absolute_b: Any = None,
) -> ResidualModel:
    """Return the model of ``R(u, m) = A u - B m - c``.

    The state is ``u = A^-1 (B m + c)``, so one linear solve is one state
    solve and ``R_u = A``, ``R_m = -B`` ([EQ-INV-REDUCED-001]); the gradient
    of ``Q`` then needs one solve with ``A'``.

    Args:
        a: ``A`` as dense rows or an object with ``shape``, ``matvec`` and
            ``rmatvec`` (a :class:`~uncertis.numerics.linalg.LinearOperator`, a
            :class:`~uncertis.numerics.linalg.CSRMatrix`).
        b: ``B`` (``n x p``) in the same two forms.
        constant: Optional ``c`` (length ``n``).
        solver: Object with ``solve(rhs)`` and ``solve_transpose(rhs)``
            (for example :class:`~uncertis.inverse.TridiagonalFactorization`),
            required when ``a`` is not dense rows. With dense rows it
            defaults to an exact-arithmetic-friendly LU factorization made
            once.
        absolute_a: Optional operator with the entrywise absolute values
            ``|A|`` (same shape, ``matvec``), used only for the backward-error
            scale ``|A||u|`` of an operator ``A``.
        absolute_b: The same for ``|B|``.

    Returns:
        A :class:`ResidualModel`; its ``solve_state`` performs the single
        solve, so ``Fraction`` inputs give exact states. Its
        ``residual_scale`` is ``| |A||u| + |B||m| + |c| |_inf`` for dense
        rows (absolute row sums) and for an operator given together with its
        ``absolute_a`` / ``absolute_b``; for an operator without one it is
        ``|A u|_inf + |B m|_inf + |c|_inf``, which can be far smaller than
        the first (a second-difference matrix on a fine mesh) and then
        refuses exact solves.

    Raises:
        ValueError: If shapes disagree, ``A`` is not square, or no solver is
            given for an operator ``A``.
        ZeroDivisionError: If dense ``A`` is singular.

    References:
        [EQ-INV-REDUCED-001], [EQ-LINALG-OP-001].

    """
    op_a, op_b = _operator(a), _operator(b)
    abs_a = None if absolute_a is None else _operator(absolute_a)
    abs_b = None if absolute_b is None else _operator(absolute_b)
    n, n2 = op_a.shape
    nb, p = op_b.shape
    if (abs_a is not None and abs_a.shape != (n, n2)) or (
        abs_b is not None and abs_b.shape != (nb, p)
    ):
        raise ValueError("absolute_a and absolute_b must have the shape of A and B")
    if n != n2:
        raise ValueError("A must be square")
    if nb != n:
        raise ValueError("B must have as many rows as A")
    c: Vec = (0,) * n if constant is None else _check_vector("constant", constant, n)
    if solver is None:
        if hasattr(a, "matvec"):
            raise ValueError("an operator A needs a solver with solve/solve_transpose")
        solver = _DenseLU(a)

    def residual(u: Vec, m: Vec) -> Sequence[Number]:
        """Return ``A u - B m - c``.

        References:
            [EQ-INV-REDUCED-001].

        """
        au, bm = op_a.matvec(u), op_b.matvec(m)
        return [x - y - z for x, y, z in zip(au, bm, c, strict=True)]

    def state_solve(
        u: Vec, m: Vec, rhs: Sequence[Number], transpose: bool
    ) -> Sequence[Number]:
        """Return ``A^-1 rhs`` or ``A'^-1 rhs``.

        References:
            [EQ-INV-REDUCED-001].

        """
        solved = solver.solve_transpose(rhs) if transpose else solver.solve(rhs)
        return list(solved)

    def state_product(
        u: Vec, m: Vec, v: Sequence[Number], transpose: bool
    ) -> Sequence[Number]:
        """Return ``A v`` or ``A' v``.

        References:
            [EQ-INV-REDUCED-001].

        """
        return list(op_a.rmatvec(v) if transpose else op_a.matvec(v))

    def parameter_transpose_product(
        u: Vec, m: Vec, p_vec: Sequence[Number]
    ) -> Sequence[Number]:
        """Return ``R_m' p = -B' p``.

        References:
            [EQ-INV-REDUCED-001].

        """
        return [-x for x in op_b.rmatvec(p_vec)]

    def parameter_product(u: Vec, m: Vec, dm: Sequence[Number]) -> Sequence[Number]:
        """Return ``R_m dm = -B dm``.

        References:
            [EQ-INV-REDUCED-001].

        """
        return [-x for x in op_b.matvec(dm)]

    def residual_scale(u: Vec, m: Vec) -> Number:
        """Return the size of the terms of ``A u - B m - c``.

        References:
            [EQ-INV-REDUCED-001].

        """
        terms = zip(
            _term_sizes(op_a, abs_a, u), _term_sizes(op_b, abs_b, m), c, strict=True
        )
        return max((x + y + abs(z) for x, y, z in terms), default=0)

    def solve_state(m: Vec, start: Vec) -> Sequence[Number]:
        """Return ``A^-1 (B m + c)``.

        References:
            [EQ-INV-REDUCED-001].

        """
        rhs = [x + y for x, y in zip(op_b.matvec(m), c, strict=True)]
        return list(solver.solve(rhs))

    return ResidualModel(
        state_size=n,
        parameter_size=p,
        residual=residual,
        state_solve=state_solve,
        state_product=state_product,
        parameter_transpose_product=parameter_transpose_product,
        parameter_product=parameter_product,
        solve_state=solve_state,
        residual_scale=residual_scale,
        name="affine residual model",
    )


@_equation("EQ-INV-REDUCED-001")
@_scientific_method("uncertis.misfit_objective", operation="inverse.objective.misfit")
def misfit_objective(
    observation: Any,
    data: Sequence[Number],
    *,
    weights: Sequence[Number] | None = None,
    prior_mean: Sequence[Number] | None = None,
    prior_weights: Sequence[Number] | None = None,
    prior_scale: Number = 1,
    parameter_size: int | None = None,
) -> StateObjective:
    """Return ``Q = 1/2 (C u - y)' W (C u - y) + (s/2) (m - m0)' P (m - m0)``.

    ``W`` and ``P`` are diagonal (the precisions: inverse variances). With a
    prior given, ``Q`` depends on ``m`` directly and ``Q_m = s P (m - m0)``;
    this is the direct objective dependence that the gradient formula
    ``Q_m + R_m' p`` must carry ([EQ-INV-REDUCED-001]).

    Args:
        observation: ``C`` as dense rows or an object with ``shape``,
            ``matvec`` and ``rmatvec``.
        data: Observations ``y``.
        weights: Positive ``W`` entries (ones if ``None``).
        prior_mean: ``m0``; with ``None`` there is no prior term.
        prior_weights: Positive ``P`` entries (ones if ``None``).
        prior_scale: The factor ``s >= 0`` (finite).
        parameter_size: Optional length of ``m``; with a prior it defaults to
            the length of ``prior_mean``. :class:`ReducedFunctional` checks it
            against the model.

    Returns:
        A :class:`StateObjective`.

    Raises:
        ValueError: If a length disagrees, a weight is not positive, or an
            entry of the prior or ``prior_scale`` is not finite.

    References:
        [EQ-INV-REDUCED-001]. The weighted least-squares goal is the
        definition used here.

    """
    op = _operator(observation)
    k = op.shape[0]
    y = _check_vector("data", data, k)
    w = (1,) * k if weights is None else _check_vector("weights", weights, k)
    if any(v <= 0 for v in w):
        raise ValueError("weights must be positive")
    if isinstance(prior_scale, bool) or not hasattr(prior_scale, "__float__"):
        raise TypeError("prior_scale must be a real number")
    if not math.isfinite(prior_scale) or prior_scale < 0:
        raise ValueError("prior_scale must be finite and non-negative")
    if prior_mean is None and prior_weights is not None:
        raise ValueError("prior_weights needs a prior_mean")
    m0 = (
        None
        if prior_mean is None
        else _check_vector("prior_mean", prior_mean, len(prior_mean))
    )
    pw = None
    if m0 is not None:
        pw = (
            (1,) * len(m0)
            if prior_weights is None
            else _check_vector("prior_weights", prior_weights, len(m0))
        )
        if any(v <= 0 for v in pw):
            raise ValueError("prior_weights must be positive")
        if parameter_size is not None and parameter_size != len(m0):
            raise ValueError("parameter_size must match the length of prior_mean")
        parameter_size = len(m0)

    def residual(u: Vec) -> list[Number]:
        """Return ``C u - y``.

        References:
            [EQ-INV-REDUCED-001].

        """
        return [a - b for a, b in zip(op.matvec(u), y, strict=True)]

    def value(u: Vec, m: Vec) -> Number:
        """Return ``Q(u, m)``.

        References:
            [EQ-INV-REDUCED-001].

        """
        r = residual(u)
        total: Number = 0
        for wi, ri in zip(w, r, strict=True):
            total = total + wi * ri * ri
        total = total / 2
        if m0 is not None and pw is not None:
            reg: Number = 0
            for pi, mi, m0i in zip(pw, m, m0, strict=True):
                reg = reg + pi * (mi - m0i) * (mi - m0i)
            total = total + prior_scale * reg / 2
        return total

    def state_gradient(u: Vec, m: Vec) -> Sequence[Number]:
        """Return ``Q_u = C' W (C u - y)``.

        References:
            [EQ-INV-REDUCED-001].

        """
        r = residual(u)
        return list(op.rmatvec([wi * ri for wi, ri in zip(w, r, strict=True)]))

    parameter_gradient = None
    if m0 is not None and pw is not None:
        m0_fixed, pw_fixed = m0, pw

        def parameter_gradient(u: Vec, m: Vec) -> Sequence[Number]:
            """Return ``Q_m = s P (m - m0)``.

            References:
                [EQ-INV-REDUCED-001].

            """
            return [
                prior_scale * pi * (mi - m0i)
                for pi, mi, m0i in zip(pw_fixed, m, m0_fixed, strict=True)
            ]

    return StateObjective(value, state_gradient, parameter_gradient, parameter_size)


# ---------------------------------------------------------------------------
# The reduced functional
# ---------------------------------------------------------------------------


@_equation("EQ-INV-REDUCED-002")
def _cache_key(point: Vec, version: int) -> tuple[Any, ...]:
    """Return the cache key of ``point``: type and value, floats by bit pattern.

    Equal values of different types (``0.5`` and ``Fraction(1, 2)``) and the
    two signed zeros give different keys, so a record is only reused for the
    parameters it was computed at.

    References:
        [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

    """
    items = tuple((type(v), v.hex() if isinstance(v, float) else v) for v in point)
    return (items, version)


class _Entry:
    """Cache entry: the state result and, once computed, the gradient record.

    References:
        [EQ-INV-REDUCED-002].

    """

    __slots__ = ("gradient", "key", "result")

    @_equation("EQ-INV-REDUCED-002")
    def __init__(self, key: tuple[Any, ...], result: StateSolveResult) -> None:
        """Store the key and the state result.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        self.key = key
        self.result = result
        self.gradient: ReducedGradient | None = None


class ReducedFunctional:
    """``J(m) = Q(u(m), m)`` with its adjoint gradient and diagnostics.

    The state solver is the model's ``solve_state`` or a damped Newton
    iteration on ``state_solve``; either way the residual ``R(u, m)`` of the
    returned state is recomputed here and the result is accepted only if
    ``|R|_inf <= state_tolerance * S``, where ``S`` is the model's
    ``residual_scale(u, m)`` (a backward-error scale) or, without one,
    ``|R(u_start, m)|_inf``; a start residual that is not finite is refused as
    ``"nonfinite"`` (give an ``initial_state`` or a ``residual_scale``). The
    adjoint is accepted only if its scaled residual is at most
    ``adjoint_tolerance``. The cache holds one entry, keyed on the type and
    value of each parameter (floats by their bit pattern) and
    :attr:`model_version`; a request for any other ``m``, including the same
    value in another number type or ``-0.0`` for ``0.0``, solves again
    ([EQ-INV-REDUCED-002]).

    Attributes:
        model: The :class:`ResidualModel`.
        objective: The :class:`StateObjective`.
        state_tolerance: Relative tolerance of the state residual.
        adjoint_tolerance: Scaled tolerance of the adjoint residual.
        max_newton_iterations: Iteration limit of the built-in Newton solver.
        model_version: Integer part of the cache key; bump it (or call
            :meth:`invalidate`) when anything behind the callbacks changes.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002].

    """

    @_equation("EQ-INV-REDUCED-002")
    def __init__(
        self,
        model: ResidualModel,
        objective: StateObjective,
        *,
        state_tolerance: float = 1e-10,
        adjoint_tolerance: float = 1e-8,
        max_newton_iterations: int = 25,
    ) -> None:
        """Validate the arguments and start with an empty cache.

        Args:
            model: The state equation.
            objective: The goal ``Q``.
            state_tolerance: Relative residual tolerance, in ``(0, 1)``.
            adjoint_tolerance: Scaled adjoint residual tolerance, ``> 0``.
            max_newton_iterations: Newton limit, an integer ``>= 1``.

        Raises:
            ValueError: On a bad tolerance, limit, or model or goal size.
            TypeError: If the model or objective has the wrong type.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        if not isinstance(model, ResidualModel):
            raise TypeError("model must be a ResidualModel")
        if not isinstance(objective, StateObjective):
            raise TypeError("objective must be a StateObjective")
        if model.state_size < 1 or model.parameter_size < 1:
            raise ValueError("state_size and parameter_size must be at least 1")
        if not 0.0 < state_tolerance < 1.0:
            raise ValueError("state_tolerance must lie in (0, 1)")
        if not adjoint_tolerance > 0.0:
            raise ValueError("adjoint_tolerance must be positive")
        if (
            isinstance(max_newton_iterations, bool)
            or not isinstance(max_newton_iterations, int)
            or max_newton_iterations < 1
        ):
            raise ValueError("max_newton_iterations must be an integer >= 1")
        if (
            objective.parameter_size is not None
            and objective.parameter_size != model.parameter_size
        ):
            raise ValueError("the objective and the model disagree on parameter_size")
        self.model = model
        self.objective = objective
        self.state_tolerance = float(state_tolerance)
        self.adjoint_tolerance = float(adjoint_tolerance)
        self.max_newton_iterations = max_newton_iterations
        self.model_version = 0
        self._entry: _Entry | None = None
        self._counts = dict.fromkeys(ReducedFunctionalCounts.__slots__, 0)

    @property
    @_equation("EQ-INV-REDUCED-002")
    def counts(self) -> ReducedFunctionalCounts:
        """Return a snapshot of the work counters.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        return ReducedFunctionalCounts(**self._counts)

    @_equation("EQ-INV-REDUCED-002")
    def reset_counts(self) -> None:
        """Set every counter to zero (the cache is kept).

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        for key in self._counts:
            self._counts[key] = 0

    @_equation("EQ-INV-REDUCED-002")
    def invalidate(self) -> None:
        """Drop the cached state; the next request solves again.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        self._entry = None

    # -- state ---------------------------------------------------------

    @_equation("EQ-INV-REDUCED-001")
    def _residual(self, u: Vec, m: Vec) -> Vec:
        """Return ``R(u, m)`` as a tuple and count the call.

        An ``ArithmeticError`` of the callback (division by zero at ``u``)
        gives a vector of ``nan``, which every caller reports as
        ``"nonfinite"``.

        References:
            [EQ-INV-REDUCED-001].

        """
        self._counts["residual_evaluations"] += 1
        try:
            out = self.model.residual(u, m)
        except ArithmeticError:
            return (math.nan,) * self.model.state_size
        if len(out) != self.model.state_size:
            raise ValueError("the residual callback returned a wrong length")
        return tuple(out)

    @_equation("EQ-INV-REDUCED-002")
    def _scale(self, u: Vec, m: Vec, start_norm: Number) -> Number:
        """Return the scale of the acceptance test at ``u``.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        callback = self.model.residual_scale
        if callback is None:
            return start_norm
        value = callback(u, m)
        if (
            isinstance(value, bool)
            or not hasattr(value, "__float__")
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("residual_scale must return a finite number >= 0")
        return value

    @_equation("EQ-INV-REDUCED-001")
    def _newton(self, m: Vec, start: Vec) -> StateSolveResult:
        """Run the damped Newton iteration ``u <- u - t R_u^-1 R``.

        References:
            [EQ-INV-REDUCED-001].

        """
        model, tol = self.model, self.state_tolerance
        u = start
        r = self._residual(u, m)
        rn = _sup(r)
        start_norm = rn
        scale = rn
        linear = 0
        if not _finite(r):
            return _result(u, rn, scale, tol, 0, 0, "nonfinite")
        for it in range(self.max_newton_iterations + 1):
            scale = self._scale(u, m, start_norm)
            if rn == 0 or rn <= tol * scale:
                return _result(u, rn, scale, tol, it, linear, "converged")
            if it == self.max_newton_iterations:
                return _result(u, rn, scale, tol, it, linear, "max_iterations")
            try:
                self._counts["state_linear_solves"] += 1
                linear += 1
                step = tuple(model.state_solve(u, m, r, False))
            except ArithmeticError:
                return _result(u, rn, scale, tol, it, linear, "singular")
            if len(step) != len(u) or not _finite(step):
                return _result(u, rn, scale, tol, it, linear, "nonfinite")
            accepted = False
            for k in range(_BACKTRACKS):
                # Division by 2**k keeps a Fraction step exact; for a float
                # it is the same operation as a multiplication by 2**-k.
                trial = tuple(x - s / 2**k for x, s in zip(u, step, strict=True))
                rt = self._residual(trial, m)
                rtn = _sup(rt)
                if _finite(rt) and rtn < (1.0 - 1e-4 * 2.0**-k) * rn:
                    u, r, rn, accepted = trial, rt, rtn, True
                    break
            if not accepted:
                return _result(u, rn, scale, tol, it, linear, "stagnation")
        return _result(u, rn, scale, tol, 0, linear, "max_iterations")

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-INV-REDUCED-002")
    def _solve(self, m: Vec) -> StateSolveResult:
        """Solve the state equation at ``m`` and verify the residual.

        References:
            [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002].

        """
        model, tol = self.model, self.state_tolerance
        n = model.state_size
        start: Vec = (
            (0,) * n
            if model.initial_state is None
            else _check_vector("initial_state", model.initial_state, n)
        )
        self._counts["state_solves"] += 1
        if model.solve_state is None:
            return self._newton(m, start)
        r0 = self._residual(start, m)
        start_norm = _sup(r0)
        if model.residual_scale is None and not _finite(r0):
            # The relative test would accept any finite residual against an
            # infinite scale; refuse instead of judging the solver.
            return _result(start, start_norm, start_norm, tol, 0, 0, "nonfinite")
        try:
            out = model.solve_state(m, start)
        except ArithmeticError:
            return _result(start, start_norm, start_norm, tol, 0, 0, "singular")
        scale = start_norm
        claimed = out.status if isinstance(out, StateSolveResult) else "converged"
        raw = out.state if isinstance(out, StateSolveResult) else out
        u = tuple(raw)
        iterations = out.iterations if isinstance(out, StateSolveResult) else 0
        if len(u) != n or not _finite(u):
            return _result(start, scale, scale, tol, iterations, 0, "nonfinite")
        r = self._residual(u, m)
        rn = _sup(r)
        scale = self._scale(u, m, start_norm)
        if not _finite(r):
            status = "nonfinite"
        elif claimed != "converged":
            status = claimed
        elif rn == 0 or rn <= tol * scale:
            status = "converged"
        else:
            status = "stagnation"
        return _result(u, rn, scale, tol, iterations, 0, status)

    @_equation("EQ-INV-REDUCED-002")
    def _get(self, m: Sequence[Number]) -> tuple[_Entry, Vec, bool]:
        """Return the cache entry for ``m``, solving on a miss.

        References:
            [EQ-INV-REDUCED-002].

        """
        point = _check_vector("m", m, self.model.parameter_size)
        key = _cache_key(point, self.model_version)
        entry = self._entry
        if entry is not None and entry.key == key:
            self._counts["cache_hits"] += 1
            return entry, point, True
        self._counts["cache_misses"] += 1
        result = self._solve(point)
        entry = _Entry(key, result)
        self._entry = entry
        return entry, point, False

    @_equation("EQ-INV-REDUCED-002")
    def state(self, m: Sequence[Number]) -> StateSolveResult:
        """Solve the state equation at ``m`` (cached).

        Args:
            m: Parameter vector.

        Returns:
            The :class:`StateSolveResult`, converged or not.

        Raises:
            TypeError: If ``m`` is not a sequence of real numbers.
            ValueError: If ``m`` has a wrong length or a non-finite entry.

        References:
            [EQ-INV-REDUCED-002].

        """
        return self._get(m)[0].result

    @_equation("EQ-INV-REDUCED-002")
    def _converged_entry(self, m: Sequence[Number]) -> tuple[_Entry, Vec, bool]:
        """Return the entry for ``m``, refusing an unconverged state.

        References:
            [EQ-INV-REDUCED-002].

        """
        entry, point, hit = self._get(m)
        if not entry.result.converged:
            raise StateSolveError(
                f"state solve of {self.model.name} did not converge: "
                f"{entry.result.stop_reason}",
                entry.result,
            )
        return entry, point, hit

    @_equation("EQ-INV-REDUCED-001")
    def value(self, m: Sequence[Number]) -> Number:
        """Return ``J(m) = Q(u(m), m)`` (one cached state solve).

        Args:
            m: Parameter vector.

        Returns:
            The goal value.

        Raises:
            StateSolveError: If the state solve is not converged.
            ValueError: If ``m`` is invalid or the goal is not finite.

        References:
            [EQ-INV-REDUCED-001].

        """
        entry, point, _ = self._converged_entry(m)
        self._counts["objective_evaluations"] += 1
        value = self.objective.value(entry.result.state, point)
        if not math.isfinite(value):
            raise ValueError("the goal value is not finite")
        return value

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-INV-REDUCED-002")
    @_scientific_method(
        "uncertis.reduced_functional.gradient",
        operation="inverse.sensitivity.reduced_goal_derivative",
    )
    def gradient(self, m: Sequence[Number]) -> ReducedGradient:
        """Return the value, adjoint and gradient at ``m``.

        One state solve (none on a cache hit) and one adjoint solve
        ``R_u' p = -Q_u``; then ``dJ/dm = Q_m + R_m' p``. The adjoint
        residual is recomputed from ``R_u' p + Q_u``. A repeated request at
        the same ``m`` returns the stored record without another solve.

        Args:
            m: Parameter vector.

        Returns:
            A :class:`ReducedGradient`; ``converged`` is false and
            ``status`` is ``"singular"``, ``"nonfinite"`` or
            ``"stagnation"`` when the adjoint solve fails or misses its
            tolerance (the gradient is then not to be used).

        Raises:
            StateSolveError: If the state solve is not converged.
            ValueError: If ``m`` is invalid.

        References:
            [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002].

        """
        entry, point, hit = self._converged_entry(m)
        if entry.gradient is not None:
            return replace(entry.gradient, cache_hit=True, counts=self.counts)
        model, goal = self.model, self.objective
        u = entry.result.state
        n, p_size = model.state_size, model.parameter_size
        self._counts["objective_evaluations"] += 1
        self._counts["gradient_evaluations"] += 1
        value = goal.value(u, point)
        q_u = _check_vector("state_gradient", goal.state_gradient(u, point), n)
        q_m: Vec = (
            (0,) * p_size
            if goal.parameter_gradient is None
            else _check_vector(
                "parameter_gradient", goal.parameter_gradient(u, point), p_size
            )
        )
        status, adjoint = "converged", (0,) * n
        adj_norm: Number | None = None
        adj_scaled: Number | None = None
        grad: Vec = (0,) * p_size
        try:
            self._counts["adjoint_solves"] += 1
            adjoint = tuple(model.state_solve(u, point, [-x for x in q_u], True))
        except ArithmeticError:
            status = "singular"
        if status == "converged":
            if len(adjoint) != n or not _finite(adjoint) or not math.isfinite(value):
                status = "nonfinite"
        if status == "converged":
            transposed = tuple(model.state_product(u, point, adjoint, True))
            defect = [a + b for a, b in zip(transposed, q_u, strict=True)]
            adj_norm = _sup(defect)
            scale = max(_sup(transposed), _sup(q_u))
            adj_scaled = adj_norm if scale == 0 else adj_norm / scale
            if not _finite(defect) or adj_scaled > self.adjoint_tolerance:
                status = "stagnation"
            rm = model.parameter_transpose_product(u, point, adjoint)
            grad = tuple(a + b for a, b in zip(q_m, rm, strict=True))
            if not _finite(grad):
                status = "nonfinite"
        record = ReducedGradient(
            parameters=point,
            value=value,
            gradient=grad,
            adjoint=adjoint,
            state=u,
            state_residual_norm=entry.result.residual_norm,
            adjoint_residual_norm=adj_norm,
            adjoint_residual=adj_scaled,
            status=status,
            converged=status == "converged",
            cache_hit=hit,
            counts=self.counts,
        )
        entry.gradient = record
        return record

    @_equation("EQ-INV-REDUCED-001")
    @_scientific_method(
        "uncertis.reduced_functional.directional_derivative",
        operation="inverse.sensitivity.reduced_goal_derivative",
    )
    def directional_derivative(
        self, m: Sequence[Number], direction: Sequence[Number]
    ) -> DirectionalDerivative:
        """Return ``dJ(m)[dm]`` by the tangent route, with its residual.

        Solves ``R_u du = -R_m dm`` and forms ``Q_u'du + Q_m'dm``. The tangent
        solve is verified like the others: ``R_u du + R_m dm`` is formed with
        ``state_product`` and ``parameter_product`` and its scaled norm must
        be at most ``adjoint_tolerance``. The route shares ``state_solve`` and
        the hand-coded ``R_m`` products with :meth:`gradient`, so agreement of
        ``value`` with ``g'dm`` is a consistency check of the transposed
        against the plain callbacks, not an independent derivative.

        Args:
            m: Parameter vector.
            direction: ``dm``.

        Returns:
            A :class:`DirectionalDerivative`; a singular or unverified
            tangent solve is flagged by ``status`` and ``converged``.

        Raises:
            StateSolveError: If the state solve is not converged.
            ValueError: If the model has no ``parameter_product`` or an
                argument is invalid.

        References:
            [EQ-INV-REDUCED-001].

        """
        model, goal = self.model, self.objective
        if model.parameter_product is None:
            raise ValueError("the model has no parameter_product (unsupported)")
        entry, point, _ = self._converged_entry(m)
        dm = _check_vector("direction", direction, model.parameter_size)
        u = entry.result.state
        n = model.state_size
        r_m_dm = tuple(model.parameter_product(u, point, dm))
        self._counts["tangent_solves"] += 1
        self._counts["state_linear_solves"] += 1
        status = "converged"
        du: Vec = (0,) * n
        try:
            du = tuple(model.state_solve(u, point, [-x for x in r_m_dm], False))
        except ArithmeticError:
            status = "singular"
        norm: Number | None = None
        scaled: Number | None = None
        total: Number = math.nan
        if status == "converged" and (len(du) != n or not _finite(du)):
            status = "nonfinite"
        if status == "converged":
            r_u_du = tuple(model.state_product(u, point, du, False))
            defect = [a + b for a, b in zip(r_u_du, r_m_dm, strict=True)]
            norm = _sup(defect)
            size = max(_sup(r_u_du), _sup(r_m_dm))
            scaled = norm if size == 0 else norm / size
            if not _finite(defect) or scaled > self.adjoint_tolerance:
                status = "stagnation"
            total = _dot(goal.state_gradient(u, point), du)
            if goal.parameter_gradient is not None:
                total = total + _dot(goal.parameter_gradient(u, point), dm)
        return DirectionalDerivative(
            parameters=point,
            direction=dm,
            value=total,
            tangent=du,
            tangent_residual_norm=norm,
            tangent_residual=scaled,
            status=status,
            converged=status == "converged",
        )


@_equation("EQ-INV-REDUCED-002")
def _result(
    u: Vec,
    norm: Number,
    scale: Number,
    tol: float,
    iterations: int,
    linear: int,
    status: str,
) -> StateSolveResult:
    """Build a :class:`StateSolveResult` with its stop sentence.

    References:
        [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

    """
    reasons = {
        "converged": "state residual reached the backward-error tolerance",
        "max_iterations": "iteration limit reached before the tolerance",
        "stagnation": "no step reduced the state residual",
        "nonfinite": "a residual, step or state was not finite",
        "singular": "the state Jacobian solve failed (singular)",
    }
    reason = reasons.get(status, f"the state solver reported {status}")
    return StateSolveResult(
        state=u,
        residual_norm=norm,
        residual_scale=scale,
        tolerance=tol,
        iterations=iterations,
        linear_solves=linear,
        status=status,
        converged=status == "converged",
        stop_reason=reason,
    )


# ---------------------------------------------------------------------------
# Adapters over existing forward models
# ---------------------------------------------------------------------------


class _Recorder:
    """Forward model that remembers the last predicted observations (internal).

    References:
        [EQ-INV-PDE-008]. No mathematical equation is evaluated.

    """

    @_equation("EQ-INV-PDE-008")
    def __init__(self, model: Any) -> None:
        """Wrap ``model``.

        References:
            [EQ-INV-PDE-008]. No mathematical equation is evaluated.

        """
        self._model = model
        self.output_dimension = model.output_dimension
        self.predicted: tuple[float, ...] = ()

    @_equation("EQ-INV-PDE-008")
    def value(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return and remember ``G(x)``.

        References:
            [EQ-INV-PDE-008].

        """
        self.predicted = tuple(self._model.value(x))
        return self.predicted

    @_equation("EQ-INV-PDE-008")
    def vjp(self, x: Sequence[float], w: Sequence[float]) -> tuple[float, ...]:
        """Return the model's ``G'(x)' w``.

        References:
            [EQ-INV-PDE-008].

        """
        return tuple(self._model.vjp(x, w))


class ForwardMapFunctional:
    """Least-squares functional over a forward model with ``value`` and ``vjp``.

    ``J(x) = 1/2 ||W (G(x) - y)||^2 + (a/2) ||x - x0||^2`` with
    ``W = diag(1/sigma)``. The forward model is any object with
    ``output_dimension``, ``value(x)`` and ``vjp(x, w)`` such as
    :class:`~uncertis.inverse.EllipticDiffusion1D`; its tangent and adjoint
    solves are the model's own, this class adds the cache, the counts and the
    common interface of :func:`taylor_test`. The misfit and its gradient
    ``G'(x)' W'W (G - y)`` are those of
    :func:`uncertis.inverse.forward.elliptic.adjoint_gradient`; this class adds the
    term ``a (x - x0)``.

    Attributes:
        model: The forward model.
        data: The observations ``y``.
        sigma: Positive standard deviations, one per observation.
        regularization: The weight ``a >= 0``.
        reference: The vector ``x0``.

    References:
        [EQ-INV-REDUCED-001], [EQ-INV-PDE-008].

    """

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-INV-PDE-008")
    def __init__(
        self,
        model: Any,
        data: Sequence[float],
        noise: float | Sequence[float],
        *,
        regularization: float = 0.0,
        reference: Sequence[float] | None = None,
    ) -> None:
        """Validate the data and store the model.

        Args:
            model: Object with ``output_dimension``, ``value`` and ``vjp``.
            data: Observations ``y``.
            noise: Positive standard deviation, scalar or one per datum.
            regularization: Non-negative weight ``a`` of the quadratic term.
            reference: ``x0`` (zeros when ``None``).

        Raises:
            ValueError: On a wrong length, a non-positive ``noise`` or a
                negative ``regularization``.

        References:
            [EQ-INV-REDUCED-001], [EQ-INV-PDE-008].

        """
        k = int(model.output_dimension)
        self.model = model
        self.data = _check_vector("data", data, k)
        if isinstance(noise, Sequence):
            sigma = _check_vector("noise", noise, k)
        else:
            sigma = _check_vector("noise", [noise] * k, k)
        if any(s <= 0 for s in sigma):
            raise ValueError("noise standard deviations must be positive")
        if not regularization >= 0.0:
            raise ValueError("regularization must be non-negative")
        self.sigma = sigma
        self.regularization = float(regularization)
        self.reference = None if reference is None else tuple(reference)
        self.model_version = 0
        self._entry: tuple[tuple[Any, ...], ReducedGradient] | None = None
        self._counts = dict.fromkeys(ReducedFunctionalCounts.__slots__, 0)

    @property
    @_equation("EQ-INV-REDUCED-002")
    def counts(self) -> ReducedFunctionalCounts:
        """Return a snapshot of the counters.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        return ReducedFunctionalCounts(**self._counts)

    @_equation("EQ-INV-REDUCED-002")
    def invalidate(self) -> None:
        """Drop the cached record.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        self._entry = None

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-INV-REDUCED-002")
    def _record(self, m: Sequence[float]) -> ReducedGradient:
        """Return the (cached) value and gradient record at ``m``.

        References:
            [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-002].

        """
        x = _check_vector("m", m, int(self.model.input_dimension))
        key = _cache_key(x, self.model_version)
        if self._entry is not None and self._entry[0] == key:
            self._counts["cache_hits"] += 1
            return replace(self._entry[1], cache_hit=True, counts=self.counts)
        self._counts["cache_misses"] += 1
        self._counts["state_solves"] += 1
        recorder = _Recorder(self.model)
        # One forward and one adjoint solve of the existing building block.
        base = adjoint_gradient(recorder, x, self.data, self.sigma)
        predicted = recorder.predicted
        ref = self.reference if self.reference is not None else (0.0,) * len(x)
        prior = math.fsum((a - b) ** 2 for a, b in zip(x, ref, strict=True))
        value = base.objective + 0.5 * self.regularization * prior
        weighted = [r / (s * s) for r, s in zip(base.residual, self.sigma, strict=True)]
        self._counts["adjoint_solves"] += 1
        grad = tuple(
            g + self.regularization * (a - b)
            for g, a, b in zip(base.gradient, x, ref, strict=True)
        )
        ok = math.isfinite(value) and _finite(grad)
        self._counts["objective_evaluations"] += 1
        self._counts["gradient_evaluations"] += 1
        record = ReducedGradient(
            parameters=x,
            value=value,
            gradient=grad,
            adjoint=tuple(weighted),
            state=predicted,
            state_residual_norm=None,
            adjoint_residual_norm=None,
            adjoint_residual=None,
            status="converged" if ok else "nonfinite",
            converged=ok,
            cache_hit=False,
            counts=self.counts,
            method="forward_map_vjp",
        )
        self._entry = (key, record)
        return record

    @_equation("EQ-INV-REDUCED-001")
    def value(self, m: Sequence[float]) -> float:
        """Return ``J(m)``; the forward and adjoint solves are cached together.

        Args:
            m: Parameters.

        Returns:
            The functional value.

        Raises:
            ValueError: If ``m`` is invalid or the value is not finite.

        References:
            [EQ-INV-REDUCED-001].

        """
        record = self._record(m)
        if not record.converged:
            raise ValueError("the functional is not finite at this point")
        return float(record.value)

    @_equation("EQ-INV-PDE-008")
    @_equation("EQ-INV-REDUCED-001")
    def gradient(self, m: Sequence[float]) -> ReducedGradient:
        """Return the value and gradient record at ``m``.

        Args:
            m: Parameters.

        Returns:
            A :class:`ReducedGradient` with ``method = "forward_map_vjp"``.

        Raises:
            ValueError: If ``m`` is invalid.

        References:
            [EQ-INV-REDUCED-001], [EQ-INV-PDE-008].

        """
        return self._record(m)


class Rk4ReducedFunctional:
    """Reduced functional of the fixed-step RK4 flow of ``x' = f(t, x, theta)``.

    A thin adapter over :func:`uncertis.numerics.rk4_adjoint_gradient`: the
    gradient is the exact derivative of the discrete objective of the actual
    RK4 map (the discrete adjoint), not of the continuous problem; the two
    differ by the global error of the method, ``O(h^4)`` for smooth data.
    ``x_0`` and its sensitivity may depend on ``theta`` through callables.
    The state solve is the forward sweep and the adjoint solve the backward
    sweep (checkpoints recomputed); one call of :meth:`value` already runs
    both sweeps of the wrapped function and caches the result, and the
    counters say so.

    Attributes:
        rhs: The right-hand side.
        step: The fixed step.
        steps: The number of steps.

    References:
        [EQ-INV-REDUCED-001], [EQ-NUM-ODE-007].

    """

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-NUM-ODE-007")
    def __init__(
        self,
        rhs: Callable[..., Sequence[Any]],
        y0: Sequence[float] | Callable[[Sequence[float]], Sequence[float]],
        *,
        step: float,
        steps: int,
        t0: float = 0.0,
        terminal_cost: Callable[..., Any] | None = None,
        running_cost: Callable[..., Any] | None = None,
        observations: Mapping[int, Sequence[float]] | None = None,
        observation_map: Callable[..., Sequence[Any]] | None = None,
        observation_weights: Sequence[float] | None = None,
        initial_sensitivity: (
            Sequence[Sequence[float]]
            | Callable[[Sequence[float]], Sequence[Sequence[float]]]
            | None
        ) = None,
        vjp_y: Callable[..., Sequence[float]] | None = None,
        vjp_theta: Callable[..., Sequence[float]] | None = None,
        checkpoint_interval: int = 1,
    ) -> None:
        """Store the problem; every argument is validated by the sweep.

        The initial state, the observations, their weights and a constant
        initial sensitivity are copied here, so a later change of the
        caller's lists cannot make a cached record disagree with the problem.

        Args:
            rhs: ``f(t, x, theta)``.
            y0: Initial state, or a callable of ``theta``.
            step: Step ``h > 0``.
            steps: Steps ``N >= 1``.
            t0: Initial time.
            terminal_cost: ``psi(x, theta)``.
            running_cost: ``l(k, t, x, theta)``.
            observations: Data by grid index.
            observation_map: ``h(t, x, theta)``.
            observation_weights: Positive weights.
            initial_sensitivity: ``dx_0/dtheta`` or a callable of ``theta``.
            vjp_y: Optional vector-Jacobian product in the state.
            vjp_theta: Optional vector-Jacobian product in the parameters.
            checkpoint_interval: Checkpoint spacing ``c >= 1``.

        References:
            [EQ-INV-REDUCED-001], [EQ-NUM-ODE-007]. No equation is evaluated
            here.

        """
        self._options: dict[str, Any] = {
            "step": step,
            "steps": steps,
            "t0": t0,
            "terminal_cost": terminal_cost,
            "running_cost": running_cost,
            "observations": (
                None
                if observations is None
                else {k: tuple(v) for k, v in observations.items()}
            ),
            "observation_map": observation_map,
            "observation_weights": (
                None if observation_weights is None else tuple(observation_weights)
            ),
            "vjp_y": vjp_y,
            "vjp_theta": vjp_theta,
            "checkpoint_interval": checkpoint_interval,
        }
        self.rhs = rhs
        self.step = step
        self.steps = steps
        self._y0 = y0 if callable(y0) else tuple(y0)
        self._sensitivity = (
            initial_sensitivity
            if initial_sensitivity is None or callable(initial_sensitivity)
            else tuple(tuple(row) for row in initial_sensitivity)
        )
        self.model_version = 0
        self._entry: tuple[tuple[Any, ...], ReducedGradient] | None = None
        self._counts = dict.fromkeys(ReducedFunctionalCounts.__slots__, 0)
        self.rhs_evaluations = 0
        self.vjp_evaluations = 0
        self.recomputed_steps = 0

    @property
    @_equation("EQ-INV-REDUCED-002")
    def counts(self) -> ReducedFunctionalCounts:
        """Return a snapshot of the counters.

        One forward and one backward sweep are counted per cache miss.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        return ReducedFunctionalCounts(**self._counts)

    @_equation("EQ-INV-REDUCED-002")
    def invalidate(self) -> None:
        """Drop the cached record.

        References:
            [EQ-INV-REDUCED-002]. No mathematical equation is evaluated.

        """
        self._entry = None

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-NUM-ODE-007")
    def _record(self, theta: Sequence[float]) -> ReducedGradient:
        """Return the cached record at ``theta`` or run both sweeps.

        References:
            [EQ-INV-REDUCED-001], [EQ-NUM-ODE-007].

        """
        point = _check_vector("theta", theta, len(theta))
        key = _cache_key(point, self.model_version)
        if self._entry is not None and self._entry[0] == key:
            self._counts["cache_hits"] += 1
            return replace(self._entry[1], cache_hit=True, counts=self.counts)
        self._counts["cache_misses"] += 1
        y0 = self._y0(point) if callable(self._y0) else self._y0
        sens = (
            self._sensitivity(point)
            if callable(self._sensitivity)
            else self._sensitivity
        )
        out = rk4_adjoint_gradient(
            self.rhs, point, y0, initial_sensitivity=sens, **self._options
        )
        self._counts["state_solves"] += 1
        self._counts["adjoint_solves"] += 1
        self._counts["objective_evaluations"] += 1
        self._counts["gradient_evaluations"] += 1
        self.rhs_evaluations += out.rhs_evaluations
        self.vjp_evaluations += out.vjp_evaluations
        self.recomputed_steps += out.recomputed_steps
        record = ReducedGradient(
            parameters=point,
            value=out.objective,
            gradient=out.gradient,
            adjoint=out.initial_adjoint,
            state=out.final_state,
            state_residual_norm=None,
            adjoint_residual_norm=None,
            adjoint_residual=None,
            status="converged",
            converged=True,
            cache_hit=False,
            counts=self.counts,
            method="rk4_adjoint",
        )
        self._entry = (key, record)
        return record

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-NUM-ODE-007")
    def value(self, theta: Sequence[float]) -> float:
        """Return the discrete objective ``Q(theta)``.

        Args:
            theta: Parameters.

        Returns:
            The objective of the fixed-step RK4 flow.

        Raises:
            ValueError: If an argument or a sweep value is invalid.

        References:
            [EQ-INV-REDUCED-001], [EQ-NUM-ODE-007].

        """
        return float(self._record(theta).value)

    @_equation("EQ-INV-REDUCED-001")
    @_equation("EQ-NUM-ODE-007")
    def gradient(self, theta: Sequence[float]) -> ReducedGradient:
        """Return the objective and its exact discrete gradient.

        Args:
            theta: Parameters.

        Returns:
            A :class:`ReducedGradient` with ``method = "rk4_adjoint"``.

        Raises:
            ValueError: If an argument or a sweep value is invalid.

        References:
            [EQ-INV-REDUCED-001], [EQ-NUM-ODE-007].

        """
        return self._record(theta)


# ---------------------------------------------------------------------------
# Taylor test
# ---------------------------------------------------------------------------


@_equation("EQ-INV-REDUCED-003")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 2.1, Theorem 2.1; Section 8.1, Eq. (8.2)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the first-order expansion and second-order remainder used in the "
        "derivative comparison. The diagnostic slope criterion is local."
    ),
)
@_scientific_method("uncertis.taylor_test", operation="inverse.gradient.taylor_check")
def taylor_test(
    functional: _Differentiable,
    m: Sequence[Number],
    direction: Sequence[Number],
    *,
    step: float = 1.0,
    levels: int = 10,
    tolerance: float = 0.25,
    min_points: int = 4,
) -> TaylorTestResult:
    """Test ``g`` against ``J`` by the second-order remainder.

    For ``h_j = step 2^-j`` (``j = 0 .. levels - 1``) the remainder
    ``R1(h) = |J(m + h dm) - J(m) - h g'dm|`` of a smooth ``J`` falls like
    ``h^2`` while ``R0(h) = |J(m + h dm) - J(m)|`` falls like ``h``
    ([EQ-INV-REDUCED-003]). A remainder at or below its rounding floor
    ``64 eps (|J_h| + |J| + h |g'dm|)`` is not used. The longest run of
    consecutive slopes ``log2(R1_j / R1_(j+1))`` within ``tolerance`` of two
    is the reported window; a wrong gradient shows slope one.

    If every ``R1`` is at or below its floor the outcome is ``"exact"`` only
    when every ``R0`` is above its floor (the change of ``J`` is resolved, so
    ``g'dm`` is confirmed); otherwise it is ``"unresolved"`` and the test does
    not pass, because a wrong gradient would look the same (a goal of size
    ``1e16`` hides every change of size one). A gradient record that is not
    converged gives ``"refused"``.

    Args:
        functional: Object with ``value(m)`` and ``gradient(m)`` returning
            a record with ``gradient``.
        m: Base point.
        direction: ``dm`` (not zero).
        step: Largest step ``h_0 > 0``.
        levels: Number of steps, an integer ``>= 3``.
        tolerance: Allowed ``|slope - 2|``.
        min_points: Steps the window must hold to pass (``>= 3``).

    Returns:
        A :class:`TaylorTestResult`; ``passed`` is the verdict and
        ``outcome`` says why.

    Raises:
        ValueError: If ``direction`` is zero or an option is invalid.

    References:
        [EQ-INV-REDUCED-003], [REF-NOCEDAL-WRIGHT-2006] (classical, not read
        here).

    """
    base = _check_vector("m", m, len(m))
    dm = _check_vector("direction", direction, len(base))
    if not any(v != 0 for v in dm):
        raise ValueError("direction must not be zero")
    if not step > 0.0 or not math.isfinite(step):
        raise ValueError("step must be positive and finite")
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 3:
        raise ValueError("levels must be an integer >= 3")
    if not tolerance > 0.0:
        raise ValueError("tolerance must be positive")
    if (
        isinstance(min_points, bool)
        or not isinstance(min_points, int)
        or min_points < 3
    ):
        raise ValueError("min_points must be an integer >= 3")
    j0 = float(functional.value(base))
    record = functional.gradient(base)
    g = record.gradient
    gradient_converged = bool(getattr(record, "converged", True))
    slope0 = float(_dot(g, dm))
    steps = tuple(step * 2.0**-j for j in range(levels))
    zeroth, first, floors = [], [], []
    for h in steps:
        shifted = [x + h * d for x, d in zip(base, dm, strict=True)]
        jh = float(functional.value(shifted))
        zeroth.append(abs(jh - j0))
        first.append(abs(jh - j0 - h * slope0))
        floors.append(64.0 * _EPS * (abs(jh) + abs(j0) + h * abs(slope0)))
    slopes = []
    for j in range(levels - 1):
        usable = first[j] > floors[j] and first[j + 1] > floors[j + 1]
        slopes.append(math.log2(first[j] / first[j + 1]) if usable else math.nan)
    below = all(r <= f for r, f in zip(first, floors, strict=True))
    resolved = all(z > f for z, f in zip(zeroth, floors, strict=True))
    exact = below and resolved
    best_start, best_len = 0, 0
    run_start = 0
    for j in range(levels):
        ok = j < levels - 1 and abs(slopes[j] - 2.0) <= tolerance
        if ok:
            if j == 0 or not (abs(slopes[j - 1] - 2.0) <= tolerance):
                run_start = j
            length = j - run_start + 2
            if length > best_len:
                best_start, best_len = run_start, length
    window = None
    mean_slope = math.nan
    if best_len:
        window = (steps[best_start], steps[best_start + best_len - 1])
        mean_slope = math.fsum(slopes[best_start : best_start + best_len - 1]) / (
            best_len - 1
        )
    if not gradient_converged:
        outcome = "refused"
    elif exact:
        outcome = "exact"
    elif below:
        outcome = "unresolved"
    elif best_len >= min_points:
        outcome = "slope_two"
    else:
        outcome = "failed"
    return TaylorTestResult(
        steps=steps,
        zeroth=tuple(zeroth),
        first=tuple(first),
        floors=tuple(floors),
        slopes=tuple(slopes),
        window=window,
        window_points=best_len,
        slope=mean_slope,
        directional_derivative=slope0,
        exact=exact,
        tolerance=float(tolerance),
        outcome=outcome,
        gradient_converged=gradient_converged,
        passed=outcome in ("exact", "slope_two"),
    )


__all__ = [
    "DirectionalDerivative",
    "ForwardMapFunctional",
    "ReducedFunctional",
    "ReducedFunctionalCounts",
    "ReducedGradient",
    "ResidualModel",
    "Rk4ReducedFunctional",
    "SingularStateError",
    "StateObjective",
    "StateSolveError",
    "StateSolveResult",
    "TaylorTestResult",
    "affine_residual_model",
    "misfit_objective",
    "taylor_test",
]
