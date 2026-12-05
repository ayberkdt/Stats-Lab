"""Matrix-free Levenberg-Marquardt for ``1/2 ||r(x)||^2`` from Jacobian products.

The Jacobian ``J(x)`` of the residual ``r: R^n -> R^m`` is reached only through
the two products ``v -> J(x) v`` (``jvp``) and ``w -> J(x)' w`` (``vjp``); it is
never formed and ``J'J`` is never formed. Each attempt solves the damped
linearized problem
``min_p ||J p + r||^2 + lambda ||D p||^2`` [EQ-OPT-OLM-001] by LSQR or LSMR on
the operator ``J D^-1`` with damping ``sqrt(lambda)`` (the change of variable
``q = D p``, which is the augmented operator ``[J; sqrt(lambda) D]`` without
stacking it), then accepts or rejects the step by the gain ratio of the true
cost against the model decrease [EQ-OPT-OLM-002] and raises or lowers the
damping accordingly. Memory is ``O(m + n)`` plus the Krylov work vectors.

Relation to the rest of the library:

- :func:`uncertis.numerics.optimize.least_squares` is the dense reference (forms
  the Jacobian by differences or a callback and ``J'J``); this module keeps
  that function unchanged and agrees with it on small problems.
- :func:`uncertis.inverse.gauss_newton_krylov` already does the matrix-free
  Gauss-Newton step with LSQR or CGLS for a *fixed* regularization weight and
  an Armijo line search. It lives one architecture layer above
  ``uncertis.numerics.optimize`` and so cannot be imported here; this module adds
  what it lacks: Marquardt-type adaptive damping by the gain ratio, accepted
  and rejected attempts with reasons, counts of every product, and a
  ``status`` word. The two share the inner solvers of
  :mod:`uncertis.numerics.linalg.krylov`.

Assumptions:
    ``r`` is continuously differentiable near the iterates and ``vjp`` is the
    exact adjoint of ``jvp`` (check it with
    :func:`uncertis.numerics.linalg.adjoint_test` on :func:`jacobian_operator`). The
    result is a local stationary point of the cost (``J'r = 0``); nothing
    certifies a global or a unique minimizer.

Common pitfalls:
    - The damping is a numerical device of the step, not a physical
      regularization: the cost minimized is the plain ``1/2 ||r||^2``.
    - ``initial_damping`` is absolute (``D = I`` by default). The classical
      Marquardt scaling by the column norms of ``J`` needs ``n`` products and
      is not computed; pass ``scaling`` if the parameters have very different
      scales.
    - ``converged`` is ``True`` only for the stop reasons ``"gradient"`` and
      ``"step"``, and ``"step"`` counts only after a step whose gain ratio
      was resolved in floating point and at least ``1/4`` (a tiny step with a
      poor ratio ends as ``"small_step"``, status ``"stagnation"``). A
      rank-deficient Jacobian converges to *a* point of the solution set: for
      a linear residual the solution nearest to ``x0`` in ``||D (x - x0)||``
      (the steps lie in the range of ``D^-2 J'``, the row space of ``J`` only
      for ``D = I``), and the result never claims full rank;
      ``max_inner_condition_estimate`` is a lower bound of the conditioning
      seen by the inner solver, not a rank certificate.
    - ``"gradient"`` rests on the ``vjp`` callback. The module checks the
      pair cheaply (``r'(J p)`` against ``g'p`` at every attempt, and one
      probe product at ``x0``) and stops with
      ``"inconsistent_derivatives"`` when they disagree beyond
      ``adjoint_tolerance``; this detects a wrong adjoint but is not a proof
      that it is right, so run :func:`uncertis.numerics.linalg.adjoint_test` too.
    - A trial point where ``r`` is not finite is a rejected step, never
      clipped; non-finite products at an accepted point stop the run with
      ``"nonfinite"``.

Experimental (added in 0.28).

References:
    [REF-NOCEDAL-WRIGHT-2006], [REF-MORE-1978], [REF-PAIGE-SAUNDERS-1982],
    [REF-FONG-SAUNDERS-2011].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis.numerics.autodiff.products import (
    jacobian_vector_product,
    value_and_vjp,
)
from uncertis.numerics.linalg import (
    CallbackOperator,
    KrylovResult,
    LinearOperator,
    Vector,
    lsmr,
    lsqr,
)

ResidualFunction = Callable[[Vector], Sequence[float]]
JacobianVectorProduct = Callable[[Vector, Vector], Sequence[float]]
JacobianTransposeProduct = Callable[[Vector, Vector], Sequence[float]]

_EPS = 2.0**-52
_CONVERGED = frozenset({"gradient", "step"})
_STATUS = {
    "gradient": "converged",
    "step": "converged",
    "max_iterations": "max_iterations",
    "budget": "budget_exhausted",
    "damping_exhausted": "stagnation",
    "small_step": "stagnation",
    "inconsistent_derivatives": "invalid_structure",
    "nonfinite": "nonfinite",
}


class _NonFiniteError(Exception):
    """Internal signal: a derivative product returned non-finite values."""


class _InconsistentError(Exception):
    """Internal signal: the dot test of ``jvp`` against ``vjp`` failed."""


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the correctly rounded inner product.

    Args:
        left: First vector.
        right: Second vector of the same length.

    Returns:
        ``sum_i left_i right_i``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.2]. No named equation is needed.

    """
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _norm(values: Sequence[float]) -> float:
    """Return the Euclidean norm with a correctly rounded sum of squares.

    Args:
        values: Real sequence.

    Returns:
        ``sqrt(sum v_i^2)``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.2]. No named equation is needed.

    """
    return math.sqrt(math.fsum(v * v for v in values))


def _vector(values: object, size: int | None, name: str) -> Vector:
    """Validate a real vector (finite) of an optional required length.

    Args:
        values: Candidate sequence of reals.
        size: Required length or ``None`` for any nonempty length.
        name: Name used in messages.

    Returns:
        The entries as a tuple of floats.

    Raises:
        TypeError: If ``values`` is not a sequence of real numbers.
        ValueError: If the length is wrong, empty or an entry is not finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    out: list[float] = []
    for entry in values:
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            raise TypeError(f"{name} must contain real numbers")
        out.append(float(entry))
    if size is None and not out:
        raise ValueError(f"{name} must be non-empty")
    if size is not None and len(out) != size:
        raise ValueError(f"{name} must have length {size}, got {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} must be finite")
    return tuple(out)


def _real(
    value: object, name: str, *, minimum: float = 0.0, strict: bool = False
) -> float:
    """Validate a finite real bounded below.

    Args:
        value: Candidate.
        name: Name used in messages.
        minimum: Lower bound.
        strict: Whether the bound is strict.

    Returns:
        The float.

    Raises:
        TypeError: If ``value`` is not real.
        ValueError: If non-finite or below the bound.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if result < minimum or (strict and result == minimum):
        relation = ">" if strict else ">="
        raise ValueError(f"{name} must be {relation} {minimum}")
    return result


def _positive_int(value: object, name: str) -> int:
    """Validate a strictly positive integer.

    Args:
        value: Candidate.
        name: Name used in messages.

    Returns:
        The integer.

    Raises:
        TypeError: If ``value`` is not an integer.
        ValueError: If ``value < 1``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


@dataclass(frozen=True, slots=True)
class OperatorLMIteration:
    """One attempt of :func:`operator_least_squares`.

    Attributes:
        attempt: Attempt index from ``0``.
        cost: ``1/2 ||r(x_k)||^2`` at the current accepted iterate.
        gradient_norm: ``||J(x_k)' r(x_k)||``.
        damping: ``lambda`` used for this attempt.
        step_norm: ``||p||`` of the trial step.
        predicted_reduction: ``-g'p - 1/2 ||J p||^2 = 1/2 (||r||^2 -
            ||r + J p||^2)`` of the linearized model (one extra ``J p``
            product).
        trial_cost: ``1/2 ||r(x_k + p)||^2`` (``nan`` if not finite or if the
            predicted reduction was not positive and no trial was made).
        rho: Actual over predicted reduction (``nan`` when no trial was made,
            the trial was not finite or the predicted reduction is below the
            rounding floor).
        accepted: Whether the trial step was taken.
        inner_iterations: Iterations of the inner LSQR or LSMR run.
        inner_stop: Stop reason of the inner solver.
        resolved: Whether ``predicted_reduction`` exceeded the rounding floor
            ``16 eps F``; when it did not, the ratio is not formed and the
            step is taken only if the cost did not rise above the floor.

    References:
        [EQ-OPT-OLM-002].

    """

    attempt: int
    cost: float
    gradient_norm: float
    damping: float
    step_norm: float
    predicted_reduction: float
    trial_cost: float
    rho: float
    accepted: bool
    inner_iterations: int
    inner_stop: str
    resolved: bool = True


@dataclass(frozen=True, slots=True)
class OperatorLeastSquaresResult:
    """Result of :func:`operator_least_squares`.

    Attributes:
        x: Final accepted iterate (never a rejected trial).
        residual: ``r(x)``, evaluated at ``x`` (not carried from a trial).
        cost: ``1/2 ||r(x)||^2``.
        residual_norm: ``||r(x)||``.
        gradient_norm: Normal-residual norm ``||J(x)' r(x)||``, from a
            product evaluated at ``x``.
        iterations: Accepted steps.
        attempts: Trial steps made (accepted plus rejected).
        converged: ``True`` only for ``stop_reason`` ``"gradient"`` or
            ``"step"``.
        stop_reason: ``"gradient"`` (``||J'r|| <= gradient_tolerance
            max(1, ||J'r||_0)``), ``"step"`` (an accepted step with
            ``||p|| <= step_tolerance (||x|| + step_tolerance)`` whose gain
            ratio was resolved and at least ``1/4``), ``"small_step"`` (the
            same small step but with an unresolved or poor ratio: not
            converged), ``"inconsistent_derivatives"`` (the dot test of
            ``jvp`` against ``vjp`` failed),
            ``"max_iterations"`` (attempts), ``"budget"`` (residual
            evaluation budget), ``"damping_exhausted"`` (``lambda`` above
            ``max_damping`` without an acceptable step) or ``"nonfinite"``.
        status: ``"converged"``, ``"max_iterations"``, ``"budget_exhausted"``,
            ``"stagnation"`` (``damping_exhausted``, ``small_step``),
            ``"invalid_structure"`` (``inconsistent_derivatives``) or
            ``"nonfinite"``.
        damping: ``lambda`` at the stop.
        history: One :class:`OperatorLMIteration` per attempt.
        residual_evaluations: Calls of the residual function.
        jvp_products: Calls of ``jvp`` (inner solver, the predicted
            reduction of each attempt and the one probe at ``x0``).
        vjp_products: Calls of ``vjp`` (inner solver plus one gradient at
            ``x0`` and one at every accepted point).
        inner_iterations: Total inner solver iterations.
        rejected_steps: Attempts that were not accepted.
        max_inner_condition_estimate: Largest condition estimate reported by
            the inner solver (a lower bound for the damped operator, ``nan``
            if none was reported); not a rank certificate.
        inner_solver: ``"lsqr"`` or ``"lsmr"``.
        max_adjoint_mismatch: Largest relative mismatch of ``r'(J p)`` and
            ``g'p`` over the probe and all attempts (``0`` for an exact
            adjoint pair, up to rounding).

    References:
        [EQ-OPT-OLM-001], [EQ-OPT-OLM-002].

    """

    x: Vector
    residual: Vector
    cost: float
    residual_norm: float
    gradient_norm: float
    iterations: int
    attempts: int
    converged: bool
    stop_reason: str
    status: str
    damping: float
    history: tuple[OperatorLMIteration, ...]
    residual_evaluations: int
    jvp_products: int
    vjp_products: int
    inner_iterations: int
    rejected_steps: int
    max_inner_condition_estimate: float
    inner_solver: str
    max_adjoint_mismatch: float = 0.0


def jacobian_operator(
    jvp: JacobianVectorProduct,
    vjp: JacobianTransposeProduct,
    x: Sequence[float],
    shape: tuple[int, int],
) -> LinearOperator:
    """Return the Jacobian at ``x`` as a :class:`LinearOperator`.

    The operator applies ``jvp(x, v)`` and ``vjp(x, w)``; use it with
    :func:`uncertis.numerics.linalg.adjoint_test` to check that the two callbacks are
    adjoint to each other before running a solver.

    Args:
        jvp: ``(x, v) -> J(x) v``.
        vjp: ``(x, w) -> J(x)' w``.
        x: Evaluation point.
        shape: ``(m, n)``, the number of residuals and of parameters.

    Returns:
        A :class:`uncertis.numerics.linalg.CallbackOperator`.

    Raises:
        TypeError: If a callback is not callable.
        ValueError: If ``x`` is empty or not finite.

    References:
        [EQ-OPT-OLM-001], [EQ-LINALG-OP-001].

    """
    point = _vector(x, None, "x")
    if not callable(jvp) or not callable(vjp):
        raise TypeError("jvp and vjp must be callable")
    return CallbackOperator(
        shape,
        lambda v: jvp(point, tuple(v)),
        lambda w: vjp(point, tuple(w)),
        name="jacobian",
    )


def derivative_product_callbacks(
    function: Callable[..., Sequence[object]],
) -> tuple[ResidualFunction, JacobianVectorProduct, JacobianTransposeProduct]:
    """Return ``(residual, jvp, vjp)`` from one function of the derivative products.

    The function is written once with operators and the functions of
    :mod:`uncertis.numerics.admath`; it must work on plain floats, forward dual
    numbers and reverse variables. The residual is a plain call; ``jvp`` is
    :func:`uncertis.numerics.jacobian_vector_product` (one forward pass) and
    ``vjp`` is :func:`uncertis.numerics.value_and_vjp` (one recording and one
    sweep). Nothing is differenced.

    Args:
        function: ``x -> r(x)`` for a tuple of numbers.

    Returns:
        The callbacks accepted by :func:`operator_least_squares`.

    Raises:
        TypeError: If ``function`` is not callable.

    References:
        [EQ-AD-PROD-001], [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008].

    """
    if not callable(function):
        raise TypeError("function must be callable")

    def residual(x: Vector) -> Sequence[float]:
        """Evaluate the function on plain floats.

        References:
            [EQ-AD-PROD-001]. No further equation is evaluated.

        """
        return [float(v) for v in function(tuple(x))]  # type: ignore[arg-type]

    def jvp(x: Vector, v: Vector) -> Sequence[float]:
        """Forward-mode product ``J(x) v``.

        References:
            [EQ-AD-PROD-001].

        """
        return jacobian_vector_product(function, x, v).product  # type: ignore[arg-type]

    def vjp(x: Vector, w: Vector) -> Sequence[float]:
        """Reverse-mode product ``J(x)' w``.

        References:
            [EQ-AD-REVERSE-001].

        """
        return value_and_vjp(function, x, w).product

    return residual, jvp, vjp


def _adjoint_mismatch(res: Vector, jv: Vector, grad: Vector, vec: Vector) -> float:
    """Return the relative dot-test mismatch ``|r'(J v) - g'v|``.

    The scale is ``||r|| ||J v|| + ||g|| ||v||``, the size of the rounding
    error of the two inner products (as in ``adjoint_test``).

    Args:
        res: Residual ``r``.
        jv: Product ``J v``.
        grad: ``g = J' r`` from the ``vjp`` callback.
        vec: Direction ``v``.

    Returns:
        The relative mismatch, ``0`` when the scale vanishes.

    References:
        [EQ-LINALG-OP-001], [EQ-OPT-OLM-002].

    """
    scale = _norm(res) * _norm(jv) + _norm(grad) * _norm(vec)
    if scale == 0.0:
        return 0.0
    return abs(_dot(res, jv) - _dot(grad, vec)) / scale


def operator_least_squares(
    residual: ResidualFunction,
    jvp: JacobianVectorProduct,
    vjp: JacobianTransposeProduct,
    x0: Sequence[float],
    *,
    gradient_tolerance: float = 1e-8,
    step_tolerance: float = 1e-12,
    max_iterations: int = 100,
    max_residual_evaluations: int | None = None,
    initial_damping: float = 1e-3,
    min_damping: float = 1e-12,
    max_damping: float = 1e16,
    damping_increase: float = 10.0,
    damping_decrease: float = 10.0,
    acceptance: float = 1e-4,
    scaling: Sequence[float] | None = None,
    inner_solver: Literal["lsqr", "lsmr"] = "lsqr",
    inner_atol: float = 1e-10,
    inner_btol: float = 1e-10,
    inner_max_iterations: int | None = None,
    adjoint_tolerance: float | None = 1e-6,
) -> OperatorLeastSquaresResult:
    """Minimize ``1/2 ||r(x)||^2`` by Levenberg-Marquardt from Jacobian products.

    At the accepted iterate ``x`` with residual ``r`` and gradient
    ``g = J' r`` one attempt does the following.

    1. Solve ``min_p ||J p + r||^2 + lambda ||D p||^2`` [EQ-OPT-OLM-001] by
       LSQR or LSMR on ``J D^-1`` with right-hand side ``-r`` and damping
       ``sqrt(lambda)``, from the zero start, then ``p = D^-1 q``. ``J'J``
       is never formed.
    2. Predicted reduction ``pred = -g'p - 1/2 ||J p||^2``, which equals
       ``1/2 (||r||^2 - ||r + J p||^2)`` [EQ-OPT-OLM-002], from one more
       ``J p`` product, so it is the exact decrease of the linearized model
       for the (inexact) ``p`` returned, without cancellation of large norms.
       ``pred <= 0`` or non-finite refuses the step.
    3. Evaluate the true cost at ``x + p``; ``rho = (F(x) - F(x + p)) / pred``.
       A non-finite trial residual is a rejection.
    4. Accept iff ``rho > acceptance``. After an accepted step ``lambda`` is
       divided by ``damping_decrease`` when ``rho > 3/4`` (floor
       ``min_damping``) and multiplied by ``damping_increase`` when
       ``rho < 1/4``; after a rejection it is multiplied by
       ``damping_increase`` and the step is recomputed at the same ``x`` from
       the same Jacobian. The thresholds ``1/4`` and ``3/4`` are those of the
       trust-region ratio test (Nocedal and Wright, Algorithm 4.1; see
       [EQ-OPT-TR-003]); the factors are this module's defaults, not
       published constants.

    The run stops when ``||J'r|| <= gradient_tolerance max(1, ||J'r||_0)``
    (``"gradient"``), after an accepted step that is small in the sense of
    ``step_tolerance`` (``"step"``), at ``max_iterations`` attempts, when the
    residual-evaluation budget would be exceeded, when ``lambda`` exceeds
    ``max_damping`` (``"damping_exhausted"``, reported as stagnation) or on
    non-finite products. Acceptance has a rounding floor as in
    [EQ-OPT-TR-003]: with ``floor = 16 eps F`` a step whose predicted
    reduction is above the floor must also have an actual reduction above it;
    when the predicted reduction is at or below the floor the ratio is
    unresolved, the step is taken only if ``F`` did not rise above the floor,
    ``lambda`` is kept, and such a step never counts as convergence. The
    dot-test check ``r'(J p) = g'p`` (free: all four quantities are at hand)
    and one probe ``J v`` at ``x0`` guard against a wrong ``vjp``. The
    returned ``x``, ``residual`` and ``gradient_norm`` always belong to the
    same accepted point.

    Args:
        residual: ``x -> r(x)``, fixed output length ``m``; may return
            non-finite values at trial points.
        jvp: ``(x, v) -> J(x) v``.
        vjp: ``(x, w) -> J(x)' w``.
        x0: Finite start; ``r(x0)`` must be finite.
        gradient_tolerance: Relative gradient tolerance ``>= 0``.
        step_tolerance: Relative step tolerance ``>= 0``.
        max_iterations: Cap on attempts ``>= 1``.
        max_residual_evaluations: Optional cap on calls of ``residual``
            (``>= 1``); the initial evaluation counts.
        initial_damping: ``lambda_0 > 0`` (absolute).
        min_damping: Floor of ``lambda`` after decreases, ``> 0``.
        max_damping: ``lambda`` above this ends the run, ``>= initial_damping``.
        damping_increase: Factor ``> 1`` for increases.
        damping_decrease: Factor ``> 1`` for decreases.
        acceptance: Acceptance threshold in ``[0, 1/4)``.
        scaling: Optional positive diagonal of ``D`` (default ones).
        inner_solver: ``"lsqr"`` or ``"lsmr"``.
        inner_atol: Inner ``atol``.
        inner_btol: Inner ``btol``.
        inner_max_iterations: Inner iteration cap (default
            ``min(2 n, 200)``).
        adjoint_tolerance: Relative tolerance of the dot test of ``jvp``
            against ``vjp`` (``None`` switches the check off); a mismatch
            above it ends the run with ``"inconsistent_derivatives"``.

    Returns:
        :class:`OperatorLeastSquaresResult`.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If an option is out of range, ``r(x0)`` is not finite, or
            a callback returns a wrong length.

    Equation:
        [EQ-OPT-OLM-001], [EQ-OPT-OLM-002].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 10.3], [REF-MORE-1978],
        [REF-PAIGE-SAUNDERS-1982], [REF-FONG-SAUNDERS-2011].

    """
    for name, fn in (("residual", residual), ("jvp", jvp), ("vjp", vjp)):
        if not callable(fn):
            raise TypeError(f"{name} must be callable")
    x = _vector(x0, None, "x0")
    n = len(x)
    gtol = _real(gradient_tolerance, "gradient_tolerance")
    stol = _real(step_tolerance, "step_tolerance")
    cap = _positive_int(max_iterations, "max_iterations")
    budget = (
        None
        if max_residual_evaluations is None
        else _positive_int(max_residual_evaluations, "max_residual_evaluations")
    )
    lam = _real(initial_damping, "initial_damping", strict=True)
    lam_min = _real(min_damping, "min_damping", strict=True)
    lam_max = _real(max_damping, "max_damping", strict=True)
    if lam_max < lam:
        raise ValueError("max_damping must be at least initial_damping")
    if lam_min > lam:
        raise ValueError("min_damping must not exceed initial_damping")
    adj_tol = (
        None
        if adjoint_tolerance is None
        else _real(adjoint_tolerance, "adjoint_tolerance", strict=True)
    )
    up = _real(damping_increase, "damping_increase", minimum=1.0, strict=True)
    down = _real(damping_decrease, "damping_decrease", minimum=1.0, strict=True)
    accept = _real(acceptance, "acceptance")
    if accept >= 0.25:
        raise ValueError("acceptance must lie in [0, 1/4)")
    if inner_solver not in ("lsqr", "lsmr"):
        raise ValueError("inner_solver must be 'lsqr' or 'lsmr'")
    solver = lsqr if inner_solver == "lsqr" else lsmr
    a_tol = _real(inner_atol, "inner_atol")
    b_tol = _real(inner_btol, "inner_btol")
    inner_cap = (
        min(2 * n, 200)
        if inner_max_iterations is None
        else _positive_int(inner_max_iterations, "inner_max_iterations")
    )
    if scaling is None:
        diag: Vector = (1.0,) * n
    else:
        diag = _vector(scaling, n, "scaling")
        if not all(v > 0.0 for v in diag):
            raise ValueError("scaling must be positive")

    counts = {"residual": 0, "jvp": 0, "vjp": 0}
    rows = 0

    def evaluate(point: Vector) -> Vector | None:
        """Return the counted residual, or ``None`` when it is not finite.

        References:
            [EQ-OPT-OLM-002].

        """
        counts["residual"] += 1
        values = residual(point)
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError("residual must return a sequence of real numbers")
        out = tuple(float(v) for v in values)
        if rows and len(out) != rows:
            raise ValueError(f"residual must return length {rows}, got {len(out)}")
        return out if all(math.isfinite(v) for v in out) else None

    def product(
        kind: str,
        callback: JacobianVectorProduct,
        point: Vector,
        vec: Vector,
        size: int,
    ) -> Vector:
        """Return a counted, length-checked, finite Jacobian product.

        Raises:
            ValueError: If the callback returns a wrong length.

        References:
            [EQ-OPT-OLM-001].

        """
        counts[kind] += 1
        out = tuple(float(v) for v in callback(point, vec))
        if len(out) != size:
            raise ValueError(f"{kind} must return length {size}, got {len(out)}")
        if not all(math.isfinite(v) for v in out):
            raise _NonFiniteError(kind)
        return out

    def scaled_operator(point: Vector) -> LinearOperator:
        """Return ``J(point) D^-1`` as an operator of counted products.

        References:
            [EQ-OPT-OLM-001], [EQ-LINALG-OP-001].

        """

        def forward(v: Vector) -> Sequence[float]:
            """Apply ``J D^-1``.

            References:
                [EQ-OPT-OLM-001].

            """
            scaled = tuple(a / s for a, s in zip(v, diag, strict=True))
            return product("jvp", jvp, point, scaled, rows)

        def backward(w: Vector) -> Sequence[float]:
            """Apply ``D^-1 J'``.

            References:
                [EQ-OPT-OLM-001].

            """
            out = product("vjp", vjp, point, tuple(w), n)
            return tuple(a / s for a, s in zip(out, diag, strict=True))

        return CallbackOperator((rows, n), forward, backward, name="scaled jacobian")

    first = evaluate(x)
    if first is None:
        raise ValueError("residual must be finite at x0")
    r = first
    rows = len(r)
    if rows == 0:
        raise ValueError("residual must be non-empty")
    cost = 0.5 * _dot(r, r)

    history: list[OperatorLMIteration] = []
    inner_total = 0
    rejected = 0
    iterations = 0
    cond_max = math.nan
    reason = "max_iterations"
    g_norm = math.nan
    mismatch_max = 0.0
    last_good = False
    try:
        g = product("vjp", vjp, x, r, n)
        g_norm = _norm(g)
        g0_norm = g_norm
        if adj_tol is not None:
            probe = (1.0 / math.sqrt(n),) * n
            mismatch_max = _adjoint_mismatch(
                r, product("jvp", jvp, x, probe, rows), g, probe
            )
        if adj_tol is not None and mismatch_max > adj_tol:
            raise _InconsistentError
        attempt = 0
        while True:
            if g_norm <= gtol * max(1.0, g0_norm):
                reason = "gradient"
                break
            if attempt >= cap:
                reason = "max_iterations"
                break
            if lam > lam_max:
                reason = "damping_exhausted"
                break
            if budget is not None and counts["residual"] >= budget:
                reason = "budget"
                break
            point = x
            operator = scaled_operator(point)
            inner: KrylovResult = solver(
                operator,
                tuple(-v for v in r),
                damping=math.sqrt(lam),
                atol=a_tol,
                btol=b_tol,
                max_iterations=inner_cap,
            )
            inner_total += inner.iterations
            if math.isfinite(inner.condition_estimate):
                cond_max = (
                    inner.condition_estimate
                    if math.isnan(cond_max)
                    else max(cond_max, inner.condition_estimate)
                )
            step = tuple(q / s for q, s in zip(inner.solution, diag, strict=True))
            step_norm = _norm(step)
            jp = product("jvp", jvp, x, step, rows)
            if adj_tol is not None:
                mismatch_max = max(mismatch_max, _adjoint_mismatch(r, jp, g, step))
                if mismatch_max > adj_tol:
                    raise _InconsistentError
            predicted = -_dot(g, step) - 0.5 * _dot(jp, jp)
            floor = 16.0 * _EPS * cost
            resolved = predicted > floor
            trial_cost = math.nan
            rho = math.nan
            accepted = False
            trial_r: Vector | None = None
            if predicted > 0.0 and math.isfinite(predicted):
                trial = tuple(a + b for a, b in zip(x, step, strict=True))
                trial_r = evaluate(trial)
                if trial_r is not None:
                    trial_cost = 0.5 * _dot(trial_r, trial_r)
                    actual = cost - trial_cost
                    if resolved:
                        rho = actual / predicted
                        accepted = rho > accept and actual > floor
                    else:
                        accepted = actual >= -floor
            history.append(
                OperatorLMIteration(
                    attempt,
                    cost,
                    g_norm,
                    lam,
                    step_norm,
                    predicted,
                    trial_cost,
                    rho,
                    accepted,
                    inner.iterations,
                    inner.stop_reason,
                    resolved,
                )
            )
            attempt += 1
            if accepted and trial_r is not None:
                x = tuple(a + b for a, b in zip(x, step, strict=True))
                r, cost = trial_r, trial_cost
                iterations += 1
                last_good = resolved and rho >= 0.25
                if resolved and rho > 0.75:
                    lam = max(lam / down, lam_min)
                elif resolved and rho < 0.25:
                    lam *= up
                g_norm = math.nan
                g = product("vjp", vjp, x, r, n)
                g_norm = _norm(g)
                if step_norm <= stol * (_norm(x) + stol):
                    reason = "step" if last_good else "small_step"
                    break
            else:
                rejected += 1
                lam *= up
    except _NonFiniteError:
        reason = "nonfinite"
    except _InconsistentError:
        reason = "inconsistent_derivatives"
    return OperatorLeastSquaresResult(
        x=x,
        residual=r,
        cost=cost,
        residual_norm=math.sqrt(2.0 * cost),
        gradient_norm=g_norm,
        iterations=iterations,
        attempts=len(history),
        converged=reason in _CONVERGED,
        stop_reason=reason,
        status=_STATUS[reason],
        damping=lam,
        history=tuple(history),
        residual_evaluations=counts["residual"],
        jvp_products=counts["jvp"],
        vjp_products=counts["vjp"],
        inner_iterations=inner_total,
        rejected_steps=rejected,
        max_inner_condition_estimate=cond_max,
        inner_solver=inner_solver,
        max_adjoint_mismatch=mismatch_max,
    )
