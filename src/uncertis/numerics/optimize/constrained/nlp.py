"""Problem and result model of small nonlinear programs.

A :class:`NonlinearProblem` states ``min f(x)`` subject to ``c(x) = 0``,
``g(x) <= 0`` and ``l <= x <= u`` with ONE sign convention for the Lagrangian,

    ``L(x, lambda, nu) = f(x) + lambda'c(x) + nu'g(x)``,  ``nu >= 0``,

so that stationarity is ``grad f + Jc'lambda + Jg'nu = 0`` and, for a bound,
``x_i <= u_i`` has the multiplier ``nu_up_i`` and ``l_i <= x_i`` the multiplier
``nu_lo_i`` (``grad f + ... + nu_up - nu_lo = 0``) [EQ-OPT-NLP-001]. The
problem carries callbacks, not a solver: the objective and its gradient, an
optional exact Hessian, and up to two :class:`ConstraintBlock` records (one
equality block, one inequality block), each with a value callback and a
Jacobian given as a dense callback or as Jacobian-vector and
transposed-vector products (the dense path forms the matrix column by column
from them: a small reference path, not a matrix-free one). A block may carry
a callback for its weighted Hessian ``sum_i w_i grad^2 c_i(x)``; without one
the exact Lagrangian Hessian does not exist, and
:meth:`NonlinearProblem.lagrangian_hessian` refuses instead of switching
silently to an approximation.

:class:`CountedProblem` wraps a problem for a solver: it counts every callback
(by kind), enforces a budget on the total, turns a callback that raises
``ValueError`` or ``ArithmeticError`` (a ``log`` of a negative number, a
division by zero) or returns a non-finite value into
:class:`NLPEvaluationError` (a point outside the domain, not a crash) and
stacks the bounds as extra inequality rows. :func:`nlp_kkt_residual` computes
the KKT residuals of a candidate ``(x, lambda, nu)`` from fresh evaluations;
:class:`NLPResult` is the outcome record of
:func:`uncertis.numerics.optimize.minimize_interior_point` and extends
:class:`uncertis.numerics.optimize.OptimizationResult` the way ``LBFGSResult`` does.

Residuals and scales. All residual norms are maximum norms (the Euclidean
norm of the stationarity vector is reported next to them). Unscaled values
are in the units of the problem. The scaled problem has the objective
``omega f``, the rows ``t_i c_i`` and ``t_i g_i`` and the multipliers
``lambda_hat_i = omega lambda_i / t_i``, ``nu_hat_i = omega nu_i / t_i``
(:class:`uncertis.numerics.ConstraintScaling`); the scaled values are

    stationarity: ``omega max_j s_j |r_j| / s_d`` with ``s_j`` the variable
    scale, ``r`` the unscaled stationarity vector and
    ``s_d = max(1, (||lambda_hat||_1 + ||nu_hat||_1) / (100 (m + p)))``,
    together with the gradient-relative bound
    ``omega max_j s_j |r_j| / max(1, omega max_j s_j |grad f_j|)`` (no
    division by ``s_d``), so that large multipliers cannot divide a residual
    that is as large as the gradient away;
    violations: ``max_i t_i |c_i|`` and ``max_i t_i [g_i]_+`` with ``t_i`` the
    constraint scale (for a bound row ``1 / s_j``);
    dual sign: ``max_i [-nu_hat_i]_+ / s_d``;
    complementarity: ``max_i |nu_hat_i t_i g_i| / s_c`` with
    ``s_c = max(1, ||nu_hat||_1 / (100 p))``.

The floor of one is a choice of units: the divisors are computed from the
multipliers of the SCALED problem, so scaling the rows (the block ``scale``
or the option ``constraint_scaling="row_norm"``) and the objective
(``objective_scale``) changes the units of the test in the intended way. Read
the unscaled values next to the scaled ones [EQ-OPT-NLP-001].

Common pitfalls:
    - The multiplier of ``g(x) <= 0`` is ``nu >= 0`` with ``L = f + nu'g``: for
      ``min (x - 2)^2`` subject to ``x - 1 <= 0`` it is ``+2``. The multiplier
      of the equality ``x + y = 1`` for ``min x^2 + y^2`` is ``-1``.
    - A callback that raises something other than ``ValueError`` or
      ``ArithmeticError`` is not a domain failure and propagates.
    - A Hessian callback returns ``sum_i w_i grad^2 c_i`` for the weights it is
      given (the multipliers), not the Hessian of one row.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-OPT-NLP-001], [REF-NOCEDAL-WRIGHT-2006].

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
from uncertis.core._checks import finite_entries, known_number
from uncertis.numerics.linalg.dense import Matrix, Vector
from uncertis.numerics.optimize._objective_unit import UNIT_ONE, ObjectiveUnit
from uncertis.numerics.optimize.results import OptimizationResult

__all__ = [
    "BarrierRecord",
    "ConstraintBlock",
    "CountedProblem",
    "EvaluationCounts",
    "InfeasibilityCertificate",
    "NLPDiagnostics",
    "NLPEvaluationError",
    "NLPKKTResidual",
    "NLPResult",
    "NonlinearProblem",
    "DerivativeCheck",
    "check_problem_derivatives",
    "nlp_kkt_residual",
]

ValueCallback = Callable[[Vector], Sequence[float]]
JacobianCallback = Callable[[Vector], Sequence[Sequence[float]]]
ProductCallback = Callable[[Vector, Vector], Sequence[float]]
HessianCallback = Callable[[Vector, Vector], Sequence[Sequence[float]]]


class NLPEvaluationError(ArithmeticError):
    """A callback was evaluated outside its domain or returned a non-finite value.

    A callback may raise it to declare a point infeasible for evaluation (for
    example ``log`` of a nonpositive number); a solver rejects the trial and
    keeps the last valid state.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """


class _ShapeError(ValueError):
    """A callback returned the wrong number of entries (a caller error).

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """


class BudgetExhaustedError(Exception):
    """Raised by :class:`CountedProblem` when the evaluation budget is used up.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """


@_equation("EQ-OPT-NLP-001")
def _positive_vector(values: Sequence[float] | None, size: int, name: str) -> Vector:
    """Return validated positive finite scales (ones when ``values`` is None).

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """
    if values is None:
        return (1.0,) * size
    out = tuple(float(v) for v in values)
    if len(out) != size:
        raise ValueError(f"{name} must have length {size}")
    if any(not (math.isfinite(v) and v > 0.0) for v in out):
        raise ValueError(f"{name} must be positive and finite")
    return out


@dataclass(frozen=True, slots=True)
class ConstraintBlock:
    """A block of ``size`` equality (``c = 0``) or inequality (``g <= 0``) rows.

    Args:
        kind: ``"equality"`` or ``"inequality"``.
        size: Number of rows (positive).
        value: ``x -> c(x)`` (a sequence of ``size`` finite numbers).
        jacobian: ``x -> J(x)`` as ``size`` rows of length ``n`` (dense).
        jvp: ``(x, v) -> J(x) v``; with ``vjp`` an alternative to ``jacobian``.
        vjp: ``(x, w) -> J(x)' w``.
        hessian: ``(x, w) -> sum_i w_i grad^2 c_i(x)`` (``n x n``); needed for
            the exact Lagrangian Hessian.
        scale: Positive typical size of each row (default ones), used for the
            scaled residuals and, with ``constraint_scaling``, for the solve.
        linear: Declares that ``c(x) = A x + b`` (affine). A solver may then
            try a checked certificate of infeasibility; the declaration is
            checked at one extra point, not proven.
        name: Label used in diagnostics.

    Raises:
        ValueError: On a wrong kind, size, scale or when no Jacobian source is
            given.

    References:
        [EQ-OPT-NLP-001].

    """

    kind: Literal["equality", "inequality"]
    size: int
    value: ValueCallback
    jacobian: JacobianCallback | None = None
    jvp: ProductCallback | None = None
    vjp: ProductCallback | None = None
    hessian: HessianCallback | None = None
    scale: Sequence[float] | None = None
    linear: bool = False
    name: str = ""

    @_equation("EQ-OPT-NLP-001")
    def __post_init__(self) -> None:
        """Validate the declaration.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        if self.kind not in ("equality", "inequality"):
            raise ValueError("kind must be 'equality' or 'inequality'")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise TypeError("size must be an integer")
        if self.size < 1:
            raise ValueError("size must be positive")
        if self.jacobian is None and self.jvp is None and self.vjp is None:
            raise ValueError("give a jacobian, a jvp or a vjp")
        object.__setattr__(
            self, "scale", _positive_vector(self.scale, self.size, "scale")
        )


@dataclass(frozen=True, slots=True)
class NonlinearProblem:
    """``min f(x)`` subject to ``c(x) = 0``, ``g(x) <= 0``, ``l <= x <= u``.

    Args:
        dimension: ``n``.
        objective: ``x -> f(x)``.
        gradient: ``x -> grad f(x)``.
        hessian: ``x -> grad^2 f(x)`` (optional).
        equality: The block ``c(x) = 0`` (or ``None``).
        inequality: The block ``g(x) <= 0`` (or ``None``).
        lower: Lower bounds (``-inf`` for none); ``None`` for no bounds.
        upper: Upper bounds (``+inf`` for none); ``None`` for no bounds.
        variable_scale: Positive typical size of each variable.
        objective_scale: Positive factor ``omega`` of the scaled stationarity.
        max_evaluations: Budget on the total number of callback evaluations
            (``None`` for none).
        name: Label.

    Raises:
        ValueError: On inconsistent data.

    References:
        [EQ-OPT-NLP-001].

    """

    dimension: int
    objective: Callable[[Vector], float]
    gradient: Callable[[Vector], Sequence[float]]
    hessian: Callable[[Vector], Sequence[Sequence[float]]] | None = None
    equality: ConstraintBlock | None = None
    inequality: ConstraintBlock | None = None
    lower: Sequence[float] | None = None
    upper: Sequence[float] | None = None
    variable_scale: Sequence[float] | None = None
    objective_scale: float = 1.0
    max_evaluations: int | None = None
    name: str = ""

    @_equation("EQ-OPT-NLP-001")
    def __post_init__(self) -> None:
        """Validate and normalise the declaration.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        n = self.dimension
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("dimension must be a positive integer")
        if self.equality is not None and self.equality.kind != "equality":
            raise ValueError("equality must be an equality block")
        if self.inequality is not None and self.inequality.kind != "inequality":
            raise ValueError("inequality must be an inequality block")
        lo = (
            (-math.inf,) * n
            if self.lower is None
            else tuple(float(v) for v in self.lower)
        )
        up = (
            (math.inf,) * n
            if self.upper is None
            else tuple(float(v) for v in self.upper)
        )
        if len(lo) != n or len(up) != n:
            raise ValueError("bounds must have length dimension")
        if any(math.isnan(v) for v in (*lo, *up)):
            raise ValueError("bounds must not be NaN")
        if any(a > b for a, b in zip(lo, up, strict=True)):
            raise ValueError("a lower bound exceeds its upper bound")
        if math.inf in lo or -math.inf in up:
            raise ValueError("no number lies between two equal infinite bounds")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", up)
        object.__setattr__(
            self,
            "variable_scale",
            _positive_vector(self.variable_scale, n, "variable_scale"),
        )
        omega = float(self.objective_scale)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError("objective_scale must be positive and finite")
        object.__setattr__(self, "objective_scale", omega)
        if self.max_evaluations is not None and (
            isinstance(self.max_evaluations, bool)
            or not isinstance(self.max_evaluations, int)
            or self.max_evaluations < 1
        ):
            raise ValueError("max_evaluations must be a positive integer or None")

    @property
    @_equation("EQ-OPT-NLP-001")
    def equality_size(self) -> int:
        """Return the number of equality rows ``m``.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return 0 if self.equality is None else self.equality.size

    @property
    @_equation("EQ-OPT-NLP-001")
    def inequality_size(self) -> int:
        """Return the number of user inequality rows ``p`` (bounds excluded).

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return 0 if self.inequality is None else self.inequality.size

    @property
    @_equation("EQ-OPT-NLP-001")
    def has_exact_hessian(self) -> bool:
        """Return whether every callback of the exact Lagrangian Hessian exists.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return (
            self.hessian is not None
            and (self.equality is None or self.equality.hessian is not None)
            and (self.inequality is None or self.inequality.hessian is not None)
        )

    @_equation("EQ-OPT-NLP-001")
    def lagrangian_hessian(
        self,
        x: Sequence[float],
        equality_multipliers: Sequence[float] = (),
        inequality_multipliers: Sequence[float] = (),
    ) -> Matrix:
        """Return ``grad^2 f + sum lambda_i grad^2 c_i + sum nu_i grad^2 g_i``.

        Bounds are linear and add no curvature. For ``min (x-2)^2 + y^2`` on
        ``x^2 + y^2 <= 1`` at ``nu = 1`` the result is ``2I + 2 nu I = 4I``.

        Args:
            x: Point.
            equality_multipliers: ``lambda`` (length ``m``).
            inequality_multipliers: ``nu`` (length ``p``).

        Returns:
            The symmetric-by-contract matrix (not symmetrised here).

        Raises:
            ValueError: If a callback of the exact Hessian is missing or a
                length is wrong.
            NLPEvaluationError: If a Hessian callback raises ``ValueError`` or
                ``ArithmeticError`` (a point outside the domain).

        Equation:
            [EQ-OPT-NLP-001].

        References:
            [EQ-OPT-NLP-001].

        """
        if not self.has_exact_hessian:
            raise ValueError("the exact Lagrangian Hessian is not available")
        point = tuple(float(v) for v in x)
        if len(equality_multipliers) != self.equality_size:
            raise ValueError("equality_multipliers has the wrong length")
        if len(inequality_multipliers) != self.inequality_size:
            raise ValueError("inequality_multipliers has the wrong length")
        assert self.hessian is not None
        try:
            rows = [list(map(float, r)) for r in self.hessian(point)]
            for block, weights in (
                (self.equality, equality_multipliers),
                (self.inequality, inequality_multipliers),
            ):
                if block is None or block.hessian is None:
                    continue
                extra = block.hessian(point, tuple(float(w) for w in weights))
                for i, row in enumerate(extra):
                    for j, value in enumerate(row):
                        rows[i][j] += float(value)
        except NLPEvaluationError:
            raise
        except (ValueError, ArithmeticError) as error:
            raise NLPEvaluationError(str(error)) from error
        return tuple(tuple(r) for r in rows)


@dataclass(frozen=True, slots=True)
class EvaluationCounts:
    """Callback evaluation counts by kind.

    Attributes:
        objective: Objective evaluations (accepted and rejected trials).
        gradient: Gradient evaluations.
        equality: Equality value evaluations.
        inequality: Inequality value evaluations.
        jacobian: Jacobian evaluations (a dense Jacobian formed from products
            counts one per product call under ``products``).
        products: ``jvp`` and ``vjp`` calls used to form dense Jacobians.
        hessian: Hessian evaluations (objective and blocks).
        failures: Evaluations that raised a domain error or returned a
            non-finite value.

    References:
        [EQ-OPT-NLP-001].

    """

    objective: int = 0
    gradient: int = 0
    equality: int = 0
    inequality: int = 0
    jacobian: int = 0
    products: int = 0
    hessian: int = 0
    failures: int = 0

    @property
    @_equation("EQ-OPT-NLP-001")
    def total(self) -> int:
        """Return the number of evaluations that count against a budget.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return (
            self.objective
            + self.gradient
            + self.equality
            + self.inequality
            + self.jacobian
            + self.products
            + self.hessian
        )


@_equation("EQ-OPT-NLP-001")
def _finite_vector(values: Sequence[float], size: int, what: str) -> Vector:
    """Return ``values`` as a finite float tuple of the given size.

    Raises:
        NLPEvaluationError: If a value is not finite.
        ValueError: If the size is wrong.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """
    out = tuple(float(v) for v in values)
    if len(out) != size:
        raise _ShapeError(f"{what} must have length {size}, got {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise NLPEvaluationError(f"{what} is not finite")
    return out


class CountedProblem:
    """A problem wrapped with call counts, a budget and domain-failure handling.

    The bounds are appended to the user inequality rows in the order
    ``[g; x_j - u_j (finite u_j); l_j - x_j (finite l_j)]``;
    :attr:`upper_index` and :attr:`lower_index` give the bound variables.

    Args:
        problem: The problem.

    References:
        [EQ-OPT-NLP-001].

    """

    @_equation("EQ-OPT-NLP-001")
    def __init__(self, problem: NonlinearProblem) -> None:
        """Wrap ``problem`` with fresh counters.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        self.problem = problem
        self.n = problem.dimension
        self.m = problem.equality_size
        self.p_user = problem.inequality_size
        assert problem.lower is not None and problem.upper is not None
        self.upper_index = tuple(
            j for j, v in enumerate(problem.upper) if math.isfinite(v)
        )
        self.lower_index = tuple(
            j for j, v in enumerate(problem.lower) if math.isfinite(v)
        )
        self.p = self.p_user + len(self.upper_index) + len(self.lower_index)
        self.unit = UNIT_ONE
        self._counts: dict[str, int] = {
            "objective": 0,
            "gradient": 0,
            "equality": 0,
            "inequality": 0,
            "jacobian": 0,
            "products": 0,
            "hessian": 0,
            "failures": 0,
        }

    @property
    @_equation("EQ-OPT-NLP-001")
    def counts(self) -> EvaluationCounts:
        """Return the counts so far.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return EvaluationCounts(**self._counts)

    @_equation("EQ-OPT-NLP-001")
    def _tick(self, kind: str, amount: int = 1) -> None:
        """Count one evaluation and enforce the budget.

        Raises:
            BudgetExhaustedError: If the budget would be exceeded.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        budget = self.problem.max_evaluations
        if budget is not None and self.counts.total + amount > budget:
            raise BudgetExhaustedError("evaluation budget exhausted")
        self._counts[kind] += amount

    @_equation("EQ-OPT-NLP-001")
    def _guard(
        self, kind: str, call: Callable[[], Sequence[float]], size: int
    ) -> Vector:
        """Run a value-type callback, turning domain errors into failures.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        self._tick(kind)
        try:
            return _finite_vector(call(), size, kind)
        except NLPEvaluationError:
            self._counts["failures"] += 1
            raise
        except _ShapeError:
            raise
        except (ValueError, ArithmeticError) as error:
            self._counts["failures"] += 1
            raise NLPEvaluationError(str(error)) from error

    @_equation("EQ-OPT-NLP-001")
    def objective(self, x: Vector) -> float:
        """Return ``f(x)`` in the unit of the run.

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-UNIT-001].

        """
        problem = self.problem
        return self.unit.scaled(
            self._guard("objective", lambda: (problem.objective(x),), 1)[0]
        )

    @_equation("EQ-OPT-NLP-001")
    def gradient(self, x: Vector) -> Vector:
        """Return ``grad f(x)`` in the unit of the run.

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-UNIT-001].

        """
        return self.unit.scaled_vector(
            self._guard("gradient", lambda: self.problem.gradient(x), self.n)
        )

    @_equation("EQ-OPT-NLP-001")
    def equality_values(self, x: Vector) -> Vector:
        """Return ``c(x)`` (empty without an equality block).

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.equality
        if block is None:
            return ()
        return self._guard("equality", lambda: block.value(x), block.size)

    @_equation("EQ-OPT-NLP-001")
    def inequality_values(self, x: Vector) -> Vector:
        """Return the stacked ``[g(x); x - u; l - x]`` (bound rows last).

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.inequality
        user: Vector = ()
        if block is not None:
            user = self._guard("inequality", lambda: block.value(x), block.size)
        problem = self.problem
        assert problem.lower is not None and problem.upper is not None
        up = tuple(x[j] - problem.upper[j] for j in self.upper_index)
        lo = tuple(problem.lower[j] - x[j] for j in self.lower_index)
        return (*user, *up, *lo)

    @_equation("EQ-OPT-NLP-001")
    def _dense(self, block: ConstraintBlock, x: Vector) -> Matrix:
        """Return the dense Jacobian of a block from its callbacks.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        n = self.n
        if block.jacobian is not None:
            self._tick("jacobian")
            try:
                rows = tuple(
                    _finite_vector(r, n, "jacobian row") for r in block.jacobian(x)
                )
            except NLPEvaluationError:
                self._counts["failures"] += 1
                raise
            except _ShapeError:
                raise
            except (ValueError, ArithmeticError) as error:
                self._counts["failures"] += 1
                raise NLPEvaluationError(str(error)) from error
            if len(rows) != block.size:
                raise ValueError("jacobian must have one row per constraint")
            return rows
        try:
            if block.jvp is not None:
                columns = []
                for j in range(n):
                    e = tuple(1.0 if i == j else 0.0 for i in range(n))
                    self._tick("products")
                    columns.append(_finite_vector(block.jvp(x, e), block.size, "jvp"))
                return tuple(
                    tuple(columns[j][i] for j in range(n)) for i in range(block.size)
                )
            assert block.vjp is not None
            out = []
            for i in range(block.size):
                e = tuple(1.0 if k == i else 0.0 for k in range(block.size))
                self._tick("products")
                out.append(_finite_vector(block.vjp(x, e), n, "vjp"))
            return tuple(out)
        except _ShapeError:
            raise
        except (ValueError, ArithmeticError) as error:
            self._counts["failures"] += 1
            raise NLPEvaluationError(str(error)) from error

    @_equation("EQ-OPT-NLP-001")
    def equality_jacobian(self, x: Vector) -> Matrix:
        """Return ``Jc(x)`` (an empty tuple without an equality block).

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.equality
        return () if block is None else self._dense(block, x)

    @_equation("EQ-OPT-NLP-001")
    def inequality_jacobian(self, x: Vector) -> Matrix:
        """Return the stacked Jacobian of ``[g; x - u; l - x]``.

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        block = self.problem.inequality
        rows: list[Vector] = []
        if block is not None:
            rows.extend(self._dense(block, x))
        n = self.n
        for j in self.upper_index:
            rows.append(tuple(1.0 if i == j else 0.0 for i in range(n)))
        for j in self.lower_index:
            rows.append(tuple(-1.0 if i == j else 0.0 for i in range(n)))
        return tuple(rows)

    @_equation("EQ-OPT-NLP-001")
    def lagrangian_hessian(
        self, x: Vector, equality: Vector, inequality_user: Vector
    ) -> Matrix:
        """Return the exact Lagrangian Hessian (counted once per callback).

        The multipliers and the matrix are in the unit of the run.

        Raises:
            NLPEvaluationError: Outside the domain or non-finite.
            ValueError: If the exact Hessian is not available.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        problem = self.problem
        callbacks = (
            1 + (problem.equality is not None) + (problem.inequality is not None)
        )
        self._tick("hessian", callbacks)
        try:
            h = self.unit.scaled_matrix(
                problem.lagrangian_hessian(
                    x,
                    self.unit.physical_vector(equality),
                    self.unit.physical_vector(inequality_user),
                )
            )
        except NLPEvaluationError:
            self._counts["failures"] += 1
            raise
        except ArithmeticError as error:
            self._counts["failures"] += 1
            raise NLPEvaluationError(str(error)) from error
        if len(h) != self.n or any(len(r) != self.n for r in h):
            raise ValueError("the Hessian must be n x n")
        if not all(math.isfinite(v) for r in h for v in r):
            self._counts["failures"] += 1
            raise NLPEvaluationError("Hessian is not finite")
        return h


@dataclass(frozen=True, slots=True)
class NLPKKTResidual:
    """KKT residuals of ``(x, lambda, nu)``, unscaled and scaled (maximum norms).

    Attributes:
        stationarity: ``||grad f + Jc'lambda + Jg'nu + nu_up - nu_lo||``.
        equality_violation: ``||c||``.
        inequality_violation: ``max(0, g_i, x_j - u_j, l_j - x_j)``.
        dual_sign_violation: ``max(0, -nu_i)`` over all inequality and bound
            multipliers.
        complementarity: ``max |nu_i g_i|`` over all inequality and bound rows.
        scaled_stationarity: See the module text.
        scaled_equality: See the module text.
        scaled_inequality: See the module text.
        scaled_dual_sign: See the module text.
        scaled_complementarity: See the module text.
        multiplier_scale: ``s_d`` (from the multipliers of the scaled problem).
        complementarity_scale: ``s_c`` (likewise).
        stationarity_euclidean: Euclidean norm of the unscaled stationarity
            vector.
        scaled_stationarity_relative: The gradient-relative scaled
            stationarity of the module text (no division by ``s_d``).

    References:
        [EQ-OPT-NLP-001].

    """

    stationarity: float
    equality_violation: float
    inequality_violation: float
    dual_sign_violation: float
    complementarity: float
    scaled_stationarity: float
    scaled_equality: float
    scaled_inequality: float
    scaled_dual_sign: float
    scaled_complementarity: float
    multiplier_scale: float
    complementarity_scale: float
    stationarity_euclidean: float = 0.0
    scaled_stationarity_relative: float = 0.0

    @property
    @_equation("EQ-OPT-NLP-001")
    def max_scaled(self) -> float:
        """Return the largest scaled component (``nan`` if any is ``nan``).

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        parts = (
            self.scaled_stationarity,
            self.scaled_stationarity_relative,
            self.scaled_equality,
            self.scaled_inequality,
            self.scaled_dual_sign,
            self.scaled_complementarity,
        )
        if any(math.isnan(v) for v in parts):
            return math.nan
        return max(parts)

    @property
    @_equation("EQ-OPT-NLP-001")
    def max_unscaled(self) -> float:
        """Return the largest unscaled component.

        References:
            [EQ-OPT-NLP-001]. No equation is evaluated.

        """
        return max(
            self.stationarity,
            self.equality_violation,
            self.inequality_violation,
            self.dual_sign_violation,
            self.complementarity,
        )


@_equation("EQ-OPT-NLP-001")
def _kkt_from_data(
    *,
    n: int,
    gradient: Vector,
    equality: Vector,
    equality_jacobian: Matrix,
    equality_multipliers: Vector,
    inequality: Vector,
    inequality_jacobian: Matrix,
    inequality_multipliers: Vector,
    equality_scale: Vector,
    inequality_scale: Vector,
    variable_scale: Vector,
    objective_scale: float,
) -> NLPKKTResidual:
    """Return the KKT residuals from evaluated data.

    ``inequality`` and ``inequality_jacobian`` are the STACKED rows (user rows,
    then bound rows, as in :class:`CountedProblem`), with one multiplier each;
    the bound rows have constant Jacobians, so the stacked form covers
    ``nu_up`` and ``nu_lo``. ``variable_scale`` has length ``n``.

    References:
        [EQ-OPT-NLP-001].

    """
    total = [
        math.fsum(
            [gradient[j]]
            + [
                equality_jacobian[i][j] * equality_multipliers[i]
                for i in range(len(equality))
            ]
            + [
                inequality_jacobian[i][j] * inequality_multipliers[i]
                for i in range(len(inequality))
            ]
        )
        for j in range(n)
    ]
    stationarity = max((abs(v) for v in total), default=0.0)
    omega = objective_scale
    weighted = max(
        (omega * variable_scale[j] * abs(total[j]) for j in range(n)),
        default=0.0,
    )
    gradient_size = max(
        (omega * variable_scale[j] * abs(gradient[j]) for j in range(n)),
        default=0.0,
    )
    # Multipliers of the scaled problem: omega lambda / t.
    eq_hat = [
        omega * v / t for v, t in zip(equality_multipliers, equality_scale, strict=True)
    ]
    in_hat = [
        omega * v / t
        for v, t in zip(inequality_multipliers, inequality_scale, strict=True)
    ]
    rows = len(equality) + len(inequality)
    l1 = math.fsum(abs(v) for v in eq_hat) + math.fsum(abs(v) for v in in_hat)
    s_d = max(1.0, l1 / (100.0 * rows)) if rows else 1.0
    p = len(inequality)
    s_c = max(1.0, math.fsum(abs(v) for v in in_hat) / (100.0 * p)) if p else 1.0
    eq_violation = max((abs(v) for v in equality), default=0.0)
    in_violation = max((max(v, 0.0) for v in inequality), default=0.0)
    sign = max((max(-v, 0.0) for v in inequality_multipliers), default=0.0)
    sign_hat = max((max(-v, 0.0) for v in in_hat), default=0.0)
    comp = max(
        (abs(v * w) for v, w in zip(inequality, inequality_multipliers, strict=True)),
        default=0.0,
    )
    comp_hat = max(
        (
            abs(h * t * v)
            for h, t, v in zip(in_hat, inequality_scale, inequality, strict=True)
        ),
        default=0.0,
    )
    return NLPKKTResidual(
        stationarity=stationarity,
        equality_violation=eq_violation,
        inequality_violation=in_violation,
        dual_sign_violation=sign,
        complementarity=comp,
        scaled_stationarity=weighted / s_d,
        scaled_equality=max(
            (t * abs(v) for t, v in zip(equality_scale, equality, strict=True)),
            default=0.0,
        ),
        scaled_inequality=max(
            (
                t * max(v, 0.0)
                for t, v in zip(inequality_scale, inequality, strict=True)
            ),
            default=0.0,
        ),
        scaled_dual_sign=sign_hat / s_d,
        scaled_complementarity=comp_hat / s_c,
        multiplier_scale=s_d,
        complementarity_scale=s_c,
        stationarity_euclidean=math.sqrt(math.fsum(v * v for v in total)),
        scaled_stationarity_relative=weighted / max(1.0, gradient_size),
    )


@_equation("EQ-OPT-UNIT-001")
def _kkt_in_callers_unit(kkt: NLPKKTResidual, unit: ObjectiveUnit) -> NLPKKTResidual:
    """Return residuals of a run in ``unit`` with the unscaled parts as given.

    Stationarity, multiplier signs and complementarity carry the unit of the
    objective; the constraint violations do not. The scaled components stay
    as the run measured them, which is what ``objective_scale = 2^k`` gives.

    References:
        [EQ-OPT-UNIT-001].

    """
    return replace(
        kkt,
        stationarity=unit.physical(kkt.stationarity),
        dual_sign_violation=unit.physical(kkt.dual_sign_violation),
        complementarity=unit.physical(kkt.complementarity),
        stationarity_euclidean=unit.physical(kkt.stationarity_euclidean),
    )


@_equation("EQ-OPT-NLP-001")
def _constraint_scales(problem: NonlinearProblem) -> tuple[Vector, Vector]:
    """Return the scales ``t_i`` of the equality rows and of the stacked rows.

    The user rows use the block ``scale``; a bound row on ``x_j`` uses
    ``1 / variable_scale_j``.

    References:
        [EQ-OPT-NLP-001]. No equation is evaluated.

    """
    counted = CountedProblem(problem)
    eq = () if problem.equality is None else tuple(problem.equality.scale or ())
    user = () if problem.inequality is None else tuple(problem.inequality.scale or ())
    assert problem.variable_scale is not None
    vs = problem.variable_scale
    bounds = tuple(1.0 / vs[j] for j in (*counted.upper_index, *counted.lower_index))
    return eq, (*user, *bounds)


@_equation("EQ-OPT-NLP-001")
@_scientific_method(
    "uncertis.nlp_kkt_residual", operation="numerics.optimize.optimality_residual"
)
def nlp_kkt_residual(
    problem: NonlinearProblem,
    x: Sequence[float],
    equality_multipliers: Sequence[float] = (),
    inequality_multipliers: Sequence[float] = (),
    lower_multipliers: Sequence[float] | None = None,
    upper_multipliers: Sequence[float] | None = None,
    equality_scales: Sequence[float] | None = None,
    inequality_scales: Sequence[float] | None = None,
) -> NLPKKTResidual:
    """Return the KKT residuals of ``(x, lambda, nu)`` from fresh evaluations.

    Args:
        problem: The problem.
        x: The point.
        equality_multipliers: ``lambda`` (length ``m``).
        inequality_multipliers: ``nu`` of the user rows (length ``p``).
        lower_multipliers: ``nu_lo`` (length ``n``, zero where the bound is
            infinite) or ``None`` for zeros.
        upper_multipliers: ``nu_up`` (length ``n``) or ``None`` for zeros.
        equality_scales: Row scales ``t_i`` of the equality rows (default: the
            block ``scale``). A result of ``constraint_scaling="row_norm"``
            carries the scales it used in ``NLPResult.equality_scales``.
        inequality_scales: Row scales of the STACKED inequality rows (user
            rows, then upper bound rows, then lower bound rows; default: the
            block ``scale`` and ``1 / variable_scale`` for the bounds), as in
            ``NLPResult.inequality_scales``.

    Returns:
        An :class:`NLPKKTResidual`.

    Raises:
        ValueError: If a length is wrong.
        NLPEvaluationError: If ``x`` is outside the domain.

    Equation:
        [EQ-OPT-NLP-001].

    References:
        [EQ-OPT-NLP-001].

    """
    for given in (
        x,
        equality_multipliers,
        inequality_multipliers,
        lower_multipliers or (),
        upper_multipliers or (),
    ):
        finite_entries(given, "point and multipliers")
    counted = CountedProblem(problem)
    point = tuple(float(v) for v in x)
    n = problem.dimension
    if len(point) != n:
        raise ValueError("x must have length dimension")
    lam = tuple(float(v) for v in equality_multipliers)
    nu = tuple(float(v) for v in inequality_multipliers)
    if len(lam) != counted.m or len(nu) != counted.p_user:
        raise ValueError("multiplier lengths must match the constraint blocks")
    lo = (
        (0.0,) * n
        if lower_multipliers is None
        else tuple(map(float, lower_multipliers))
    )
    up = (
        (0.0,) * n
        if upper_multipliers is None
        else tuple(map(float, upper_multipliers))
    )
    if len(lo) != n or len(up) != n:
        raise ValueError("bound multipliers must have length dimension")
    stacked = (
        *nu,
        *(up[j] for j in counted.upper_index),
        *(lo[j] for j in counted.lower_index),
    )
    eq_scale, in_scale = _constraint_scales(problem)
    if equality_scales is not None:
        eq_scale = tuple(float(v) for v in equality_scales)
    if inequality_scales is not None:
        in_scale = tuple(float(v) for v in inequality_scales)
    if len(eq_scale) != counted.m or len(in_scale) != counted.p:
        raise ValueError("row scales must match the constraint rows")
    if any(not (math.isfinite(v) and v > 0.0) for v in (*eq_scale, *in_scale)):
        raise ValueError("row scales must be positive and finite")
    assert problem.variable_scale is not None
    return _kkt_from_data(
        n=n,
        gradient=counted.gradient(point),
        equality=counted.equality_values(point),
        equality_jacobian=counted.equality_jacobian(point),
        equality_multipliers=lam,
        inequality=counted.inequality_values(point),
        inequality_jacobian=counted.inequality_jacobian(point),
        inequality_multipliers=stacked,
        equality_scale=eq_scale,
        inequality_scale=in_scale,
        variable_scale=tuple(problem.variable_scale),
        objective_scale=problem.objective_scale,
    )


@dataclass(frozen=True, slots=True)
class DerivativeCheck:
    """Agreement of the callbacks with central differences at one point.

    Every error is relative: ``max |a - b| / max(1, max |b|)`` with ``b`` the
    central-difference value (step ``step (1 + |x_j|)``). A check at one point
    refutes a wrong callback; it does not prove a right one.

    Attributes:
        gradient_error: Gradient against differences of ``f``.
        equality_error: Equality Jacobian against differences of ``c``.
        inequality_error: Inequality Jacobian against differences of ``g``.
        hessian_asymmetry: ``max |H_ij - H_ji|`` of the Lagrangian Hessian at
            the given multipliers (``nan`` without an exact Hessian).
        hessian_error: Hessian against differences of the Lagrangian
            gradient (``nan`` without an exact Hessian).
        step: The relative step.
        ok: Whether every available error is at most ``tolerance``.

    References:
        [EQ-OPT-NLP-001].

    """

    gradient_error: float
    equality_error: float
    inequality_error: float
    hessian_asymmetry: float
    hessian_error: float
    step: float
    ok: bool


@_equation("EQ-OPT-NLP-001")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1, Eqs. (8.7)-(8.12)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives centered differences and derivative approximations. The "
        "simultaneous problem-wide tolerance report is local."
    ),
)
@_scientific_method(
    "uncertis.check_problem_derivatives",
    operation="numerics.optimize.derivative_verification",
)
def check_problem_derivatives(
    problem: NonlinearProblem,
    x: Sequence[float],
    equality_multipliers: Sequence[float] | None = None,
    inequality_multipliers: Sequence[float] | None = None,
    *,
    step: float = 1e-6,
    tolerance: float = 1e-5,
) -> DerivativeCheck:
    """Compare the gradient, Jacobians and Hessian with central differences.

    Args:
        problem: The problem.
        x: The point (inside the domain, with the differences too).
        equality_multipliers: ``lambda`` for the Lagrangian (default ones).
        inequality_multipliers: ``nu`` (default ones).
        step: Relative difference step.
        tolerance: Acceptance threshold of every relative error.

    Returns:
        A :class:`DerivativeCheck`.

    Raises:
        NLPEvaluationError: If a difference point is outside the domain.
        ValueError: If a length is wrong.

    Equation:
        [EQ-OPT-NLP-001].

    References:
        [EQ-OPT-NLP-001], [REF-NOCEDAL-WRIGHT-2006].

    """
    known_number(tolerance, "tolerance")
    counted = CountedProblem(problem)
    n = problem.dimension
    point = tuple(float(v) for v in x)
    if len(point) != n:
        raise ValueError("x must have length dimension")
    lam = (
        (1.0,) * counted.m
        if equality_multipliers is None
        else tuple(equality_multipliers)
    )
    nu = (
        (1.0,) * counted.p_user
        if inequality_multipliers is None
        else tuple(inequality_multipliers)
    )

    def shifted(j: int, sign: float) -> Vector:
        """Return ``x`` moved by ``sign * h_j`` along coordinate ``j``.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No equation is evaluated.

        """
        h = step * (1.0 + abs(point[j]))
        return tuple(v + (sign * h if i == j else 0.0) for i, v in enumerate(point))

    def width(j: int) -> float:
        """Return the central-difference width ``2 h_j``.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No equation is evaluated.

        """
        return 2.0 * step * (1.0 + abs(point[j]))

    def relative(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
        """Return ``max |a - b| / max(1, max |b|)``.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No equation is evaluated.

        """
        diff = max(
            (
                abs(u - v)
                for ra, rb in zip(a, b, strict=True)
                for u, v in zip(ra, rb, strict=True)
            ),
            default=0.0,
        )
        ref = max((abs(v) for rb in b for v in rb), default=0.0)
        return diff / max(1.0, ref)

    grad = counted.gradient(point)
    fd_grad = tuple(
        (counted.objective(shifted(j, 1.0)) - counted.objective(shifted(j, -1.0)))
        / width(j)
        for j in range(n)
    )
    gradient_error = relative((grad,), (fd_grad,))
    errors = [gradient_error]

    def jac_error(rows: Matrix, values: Callable[[Vector], Vector]) -> float:
        """Return the relative error of a Jacobian against differences.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No equation is evaluated.

        """
        columns = [
            tuple(
                (a - b) / width(j)
                for a, b in zip(
                    values(shifted(j, 1.0)), values(shifted(j, -1.0)), strict=True
                )
            )
            for j in range(n)
        ]
        fd = tuple(tuple(columns[j][i] for j in range(n)) for i in range(len(rows)))
        return relative(rows, fd)

    eq_error = 0.0
    if problem.equality is not None:
        eq_error = jac_error(counted.equality_jacobian(point), counted.equality_values)
        errors.append(eq_error)
    in_error = 0.0
    if problem.inequality is not None:
        block = problem.inequality
        rows = counted._dense(block, point)
        in_error = jac_error(
            rows,
            lambda z: counted._guard("inequality", lambda: block.value(z), block.size),
        )
        errors.append(in_error)
    asym = math.nan
    h_error = math.nan
    if problem.has_exact_hessian:
        hess = counted.lagrangian_hessian(point, lam, nu)
        asym = max(abs(hess[i][j] - hess[j][i]) for i in range(n) for j in range(n))

        def lagrangian_gradient(z: Vector) -> Vector:
            """Return ``grad f + Jc'lambda + Jg'nu`` at ``z``.

            References:
                [EQ-OPT-NLP-001]. No equation is evaluated.

            """
            g = list(counted.gradient(z))
            if problem.equality is not None:
                jc = counted.equality_jacobian(z)
                for i, row in enumerate(jc):
                    for j in range(n):
                        g[j] += lam[i] * row[j]
            if problem.inequality is not None:
                jg = counted._dense(problem.inequality, z)
                for i, row in enumerate(jg):
                    for j in range(n):
                        g[j] += nu[i] * row[j]
            return tuple(g)

        columns = [
            tuple(
                (a - b) / width(j)
                for a, b in zip(
                    lagrangian_gradient(shifted(j, 1.0)),
                    lagrangian_gradient(shifted(j, -1.0)),
                    strict=True,
                )
            )
            for j in range(n)
        ]
        fd_h = tuple(tuple(columns[j][i] for j in range(n)) for i in range(n))
        h_error = relative(hess, fd_h)
        errors.append(h_error)
        errors.append(asym / max(1.0, max(abs(v) for r in hess for v in r)))
    return DerivativeCheck(
        gradient_error=gradient_error,
        equality_error=eq_error,
        inequality_error=in_error,
        hessian_asymmetry=asym,
        hessian_error=h_error,
        step=step,
        ok=all(e <= tolerance for e in errors),
    )


@dataclass(frozen=True, slots=True)
class InfeasibilityCertificate:
    """A Farkas vector of an affine system, and what has been verified of it.

    For ``A_eq x + b_eq = 0`` and ``A_in x + b_in <= 0`` (the bounds are
    rows of the second system), ``y_eq`` free, ``y_in >= 0`` with
    ``A_eq'y_eq + A_in'y_in = 0`` and ``b_eq'y_eq + b_in'y_in > 0`` proves that
    no ``x`` satisfies the system: a feasible ``x`` gives ``y_eq'(A_eq x +
    b_eq) = 0`` and ``y_in'(A_in x + b_in) <= 0``, hence ``(A'y)'x + b'y <=
    0``, that is ``b'y <= 0`` [EQ-OPT-NLP-004]. The argument needs ``A'y = 0``
    EXACTLY: with ``A'y`` merely small, a feasible point of a large norm can
    exist.

    Attributes:
        equality: ``y_eq`` (rounded to floats when ``verification`` is
            ``"exact"``; the exact rational vector is ``exact_equality``).
        inequality: ``y_in`` over the stacked inequality rows (bounds last).
        gap: ``b'y`` (positive), computed with exact rationals and then rounded
            to float.
        stationarity: ``||A'y||_inf`` of the stored floats ``equality`` and
            ``inequality``, computed in exact rational arithmetic and rounded.
        verification: ``"exact"``: ``exact_equality`` and ``exact_inequality``
            are rational vectors with ``A'y = 0`` EXACTLY on the stored float
            data, ``y_in >= 0`` and ``b'y > 0``; the system is infeasible and
            the status is ``"infeasible_certified"``. ``"compensated"``: no such
            vector was found; the stored floats nearly satisfy the conditions
            (``||A'y||`` below ``1e-10`` of the sum of the absolute terms,
            ``b'y`` above ``1e-6`` of the absolute terms). That is EVIDENCE, not
            a proof, and the status is ``"suspected_infeasible"``.
        exact_equality: Rational ``y_eq`` (empty unless exact).
        exact_inequality: Rational ``y_in`` (empty unless exact).
        box_radius: For a ``"compensated"`` vector, the radius ``R = b'y /
            ||A'y||_1`` (exact arithmetic on the stored floats) such that no
            feasible ``x`` has ``||x||_inf < R``; ``inf`` when ``A'y = 0``.

    References:
        [EQ-OPT-NLP-004].

    """

    equality: Vector
    inequality: Vector
    gap: float
    stationarity: float
    verification: Literal["exact", "compensated"]
    exact_equality: tuple[Fraction, ...] = ()
    exact_inequality: tuple[Fraction, ...] = ()
    box_radius: float = math.inf


@dataclass(frozen=True, slots=True)
class BarrierRecord:
    """One iteration of the barrier method.

    Attributes:
        iteration: Iteration index (0 is the start).
        mu: Barrier parameter in force.
        barrier_residual: Scaled barrier KKT residual (with ``s nu - mu``).
        kkt_residual: Scaled ORIGINAL KKT residual, the quantity that decides
            convergence.
        objective: ``f(x)``.
        infeasibility: ``||T c||_1 + ||T (g + s)||_1`` (scaled rows).
        primal_step: Accepted primal step length (0 for a rejected iteration).
        dual_step: Dual step length.
        primal_shift: ``delta`` added to the reduced Hessian.
        dual_shift: ``gamma`` of the constraint block.
        trials: Trial points evaluated by the line search.
        accepted: Whether a step was accepted.

    References:
        [EQ-OPT-NLP-002].

    """

    iteration: int
    mu: float
    barrier_residual: float
    kkt_residual: float
    objective: float
    infeasibility: float
    primal_step: float
    dual_step: float
    primal_shift: float
    dual_shift: float
    trials: int
    accepted: bool


@dataclass(frozen=True, slots=True)
class NLPDiagnostics:
    """Degeneracy diagnostics at the returned point (they decide no status).

    Attributes:
        active_inequalities: Labels (``"g[i]"``, ``"upper[j]"``, ``"lower[j]"``)
            of rows with ``scaled g_i >= -activity_tolerance`` that carry a
            multiplier above the tolerance (strongly active).
        weakly_active: Labels of rows that are active with a multiplier below
            the tolerance (strict complementarity fails for them).
        strict_complementarity: ``False`` if ``weakly_active`` is not empty.
        active_rank: Numerical rank of the Jacobian of the equality rows and
            the active inequality rows, with each row divided by its largest
            entry at the START (a row that has collapsed since then counts as
            small).
        active_rows: Number of those rows.
        active_sigma_min: Smallest singular value of that normalised matrix.
        licq: ``"holds"`` when ``active_rank == active_rows`` and
            ``active_sigma_min > licq_tolerance``, else ``"fails"`` (the
            multipliers are then not unique or the Jacobian is singular; a
            ``"converged"`` status then says so in its message).
        row_norm_spread: Largest over smallest start Jacobian row norm.
        regularization_events: Iterations that needed a nonzero shift.
        max_primal_shift: Largest ``delta``.
        max_dual_shift: Largest ``gamma`` (used only when the factorization
            of the unshifted system had a zero pivot or a zero eigenvalue).
        derivative_claim: Always ``"none"``: convergence of the solver is no
            claim that the solution map is differentiable (see the sensitivity
            routines for that).

    References:
        [EQ-OPT-NLP-001].

    """

    active_inequalities: tuple[str, ...]
    weakly_active: tuple[str, ...]
    strict_complementarity: bool
    active_rank: int
    active_rows: int
    active_sigma_min: float
    licq: Literal["holds", "fails"]
    row_norm_spread: float
    regularization_events: int
    max_primal_shift: float
    max_dual_shift: float
    derivative_claim: str = "none"


@dataclass(frozen=True, slots=True)
class NLPResult(OptimizationResult):
    """Outcome of :func:`uncertis.numerics.optimize.minimize_interior_point`.

    Extends :class:`OptimizationResult`: ``x``, ``value`` (``f(x)``),
    ``gradient_norm`` (the Euclidean norm of the UNSCALED stationarity
    vector ``grad f + Jc'lambda + Jg'nu``; the maximum norm is
    ``kkt.stationarity``), ``iterations``
    (accepted steps), ``evaluations`` (all callback evaluations), ``converged``
    (true only when ``status == "converged"``) and ``message``.

    A result for a start that could not be used (``"unsupported"``,
    ``"nonfinite"`` at the start, ...) holds ``nan`` in ``value``,
    ``gradient_norm`` and ``barrier_residual``; two such results do not
    compare equal with ``==`` (``nan != nan``), so compare their ``repr``.

    Args:
        status: ``"converged"``, ``"max_iterations"``, ``"budget_exhausted"``,
            ``"stagnation"``, ``"nonfinite"``, ``"singular"``,
            ``"invalid_structure"``, ``"unsupported"``,
            ``"infeasible_certified"`` or ``"suspected_infeasible"``.
            ``"converged"`` needs the scaled ORIGINAL KKT residual within the
            tolerance, never the barrier residual alone.
        stop_reason: Short label: ``"kkt"``, ``"max_iterations"``,
            ``"budget"``, ``"stagnation"``, ``"nonfinite"``, ``"singular"``,
            ``"structure"``, ``"unsupported"``, ``"certificate"`` or
            ``"suspected_infeasible"`` (``message`` carries the sentence).
        equality_multipliers: ``lambda`` (``L = f + lambda'c + nu'g``).
        inequality_multipliers: ``nu`` of the user rows (positive).
        lower_multipliers: ``nu_lo`` (length ``n``, zero without a bound).
        upper_multipliers: ``nu_up`` (length ``n``).
        slacks: Slack iterate ``s`` of the stacked rows (``g + s = 0``).
        kkt: Unscaled and scaled original KKT residuals at ``x``.
        barrier_residual: Scaled barrier residual at the end.
        mu: Final barrier parameter.
        counts: Evaluation counts.
        accepted_steps: Steps accepted.
        rejected_steps: Trial points rejected (domain failure or merit).
        dual_resets: Times ``nu`` was reset to ``mu / s``.
        history: One record per iteration.
        diagnostics: Degeneracy diagnostics.
        certificate: A Farkas vector of an affine system, or ``None``; with
            ``status == "infeasible_certified"`` it is exactly verified, with
            ``"suspected_infeasible"`` it may be compensated evidence only.
        equality_scales: Row scales ``t_i`` of the equality rows used by the
            solve and by ``kkt``.
        inequality_scales: Row scales of the stacked inequality rows (user
            rows, upper bounds, lower bounds), likewise; pass both to
            :func:`nlp_kkt_residual` to reproduce ``kkt``.
        infeasibility: ``max`` of the scaled violations at ``x``.
        method: ``"primal_dual_interior_point"``.
        objective_scale: Factor ``omega`` of the scaled residuals and of the
            iteration: that of the problem, or the power of two chosen at the
            start when the problem leaves it at one and its objective is
            small [EQ-OPT-UNIT-001].

    References:
        [EQ-OPT-NLP-001], [EQ-OPT-NLP-002].

    """

    status: str
    stop_reason: str
    equality_multipliers: Vector
    inequality_multipliers: Vector
    lower_multipliers: Vector
    upper_multipliers: Vector
    slacks: Vector
    kkt: NLPKKTResidual | None
    barrier_residual: float
    mu: float
    counts: EvaluationCounts
    accepted_steps: int
    rejected_steps: int
    dual_resets: int
    history: tuple[BarrierRecord, ...] = field(default_factory=tuple)
    diagnostics: NLPDiagnostics | None = None
    certificate: InfeasibilityCertificate | None = None
    infeasibility: float = math.nan
    equality_scales: Vector = ()
    inequality_scales: Vector = ()
    method: str = "primal_dual_interior_point"
    objective_scale: float = 1.0
