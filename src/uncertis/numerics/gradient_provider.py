"""One typed protocol for the routes that return a value and a gradient.

The library reaches a gradient by several routes that do not share a return
type: :class:`~uncertis.numerics.GradientEvaluator` (a tuple, with the method
kept as mutable state), the derivative products of
:mod:`uncertis.numerics.autodiff.products` (a
:class:`~uncertis.numerics.DerivativeProduct`), and the two adjoint sweeps of
the fixed-step RK4 flow (:class:`~uncertis.numerics.AdjointGradient` and
:class:`~uncertis.numerics.EventAdjointGradient`). This module adds one
protocol, :class:`GradientProvider`, and thin adapters that make each of those
routes satisfy it. No wrapped function changes its result or signature: an
adapter calls the route unchanged and reads what it returned.

A provider returns a :class:`GradientResult`:

``value`` and ``gradient``
    The scalar value and its gradient as a tuple of floats. The evaluator
    adapter returns ``None`` for the gradient when the value is not finite
    (it skips the derivative work, as
    :meth:`GradientEvaluator.value_and_gradient` does). The other adapters do
    not make that test: at an infinite value the product routes return a
    gradient (possibly infinite or NaN), and the adjoint routes refuse a
    non-finite state or gradient with ``ValueError``. A consumer must test
    ``math.isfinite`` of the value and of every entry itself.
``method``
    The route that actually ran, one of :data:`GRADIENT_METHODS`:
    ``"forward"``, ``"reverse"``, ``"adjoint"``, ``"finite-difference"`` or
    ``"analytic"``. For a request that fell back (``"auto"``), this is the
    method that produced the numbers and ``requested`` and
    ``fallback_reason`` say what was asked and why it changed.
``exact`` and ``step``
    ``exact`` is true when the result is the derivative of the program that
    was run, up to rounding (forward, reverse, adjoint through taped
    functions). For ``"analytic"`` it is true because the caller passed a
    callable as the gradient: that is the caller's claim of exactness, which
    the library does not check (and ``exact_only`` accepts every such
    callable). It is false for finite differences, and then ``step`` is the
    step the caller declared for the injected difference rule, or ``None``
    when none was declared (the adapter cannot read the step of a callable it
    did not write). The adjoint adapters report ``exact=False`` with a note
    when the caller supplied ``vjp_y``, ``vjp_theta`` or ``event_gradient``:
    the library then differentiates only part of the program and cannot see
    whether the supplied derivative is right. A result with method
    ``"finite-difference"`` can never be ``exact``.
``function_evaluations`` and ``backward_sweeps``
    Work for this one request. The meaning depends on the route, and the
    protocol does not unify it:

    - Evaluator adapter: ``function_evaluations`` is the number of calls of
      your function (a taped reverse call or a dual call is one call; a failed
      dual trial counts); ``backward_sweeps`` is 1 for a reverse gradient, else
      0.
    - Product adapters: the same, from the product records (forward mode: one
      pass per coordinate).
    - ``Rk4AdjointProvider``: ``function_evaluations`` is the *plain*
      right-hand-side evaluations plus plain cost evaluations of the record;
      the right-hand side is also called on the tape inside every
      vector-Jacobian product (4 per step, unless ``vjp_y`` and ``vjp_theta``
      are given) and those calls are *not* included (see ``counts`` for
      ``vjp_evaluations`` and ``cost_gradient_evaluations``).
      ``backward_sweeps`` is 1: the sweep backward in time, not the number of
      tape sweeps.
    - ``Rk4EventAdjointProvider``: plain right-hand-side plus event
      evaluations; the cost function has no counter in the record and is not
      counted. ``backward_sweeps`` is 1 as above.
    - ``Rk4EventResetAdjointProvider``: as the previous one, including the
      plain evaluations of the screening pass after the reset; the reset map
      and the cost are not counted. ``backward_sweeps`` is 1.

    Value work and gradient work are not reported separately (a
    finite-difference request reports one total, one value call plus the
    calls of the rule).

Strict policy
    A consumer that must not receive an approximation uses
    ``exact_only=True`` on :class:`EvaluatorGradientProvider` or wraps any
    provider in :class:`ExactOnlyProvider`. An approximate result is then
    refused with :class:`ApproximateGradientError`, which names the route and
    the reason. The evaluator provider refuses before the finite-difference
    work is done when the value is finite, and after the (value-only) float
    evaluation when it is not; the generic wrapper refuses after the wrapped
    provider has returned (the work is done and discarded). A refusal is per
    request: the evaluator provider discards the evaluator that fell back, so
    the next request starts again in the requested mode (a point where forward
    mode works is served, a point where it fails is refused again, and the
    reason quoted always belongs to the point just tried). ``exact_only``
    accepts every analytic callable, as that is the caller's claim, and
    refuses the adjoint adapters when user derivatives are supplied.

Cross-check
    :func:`compare_gradients` evaluates two providers at the same points and
    reports, per coordinate, the largest relative difference
    ``|a - b| / max(|a|, |b|, floor)``. A NaN entry, an infinite entry against
    anything but an infinity of the same sign, and a point where only one
    provider has a gradient count as disagreement (``inf``); an infinity of
    the same sign on both sides counts as agreement (both routes report the
    same overflow). It is a diagnostic: agreement between two routes does not
    prove either is right when they share a primitive.

Assumptions:
    The wrapped function is a scalar function of a tuple of numbers; forward
    and reverse routes need it written with operators and
    :class:`~uncertis.numerics.admath`. ``exact`` states the kind of route,
    not an error bound: a function that is not differentiable at the point
    still returns the convention of the route (see
    :func:`~uncertis.numerics.strict_kinks`).

Common pitfalls:
    - ``method`` of a result is the route that ran, not the one requested; an
      ``"auto"`` evaluator that fell back reports ``"finite-difference"`` and
      keeps the failure text in ``fallback_reason``.
    - The step of a finite-difference result is declared by the caller; it is
      not measured.
    - ``exact=True`` for an analytic gradient is the caller's claim. Use
      :func:`compare_gradients` against an independent route to test it.
    - A relative difference of two gradients that are both zero is 0; if one
      is zero and the other is not, it is 1 unless ``floor`` is given.

Not unified: second derivatives (a Hessian-vector product has its own record,
:class:`~uncertis.numerics.DerivativeProduct`), vector-valued functions, the
implicit-function adjoints of :mod:`uncertis.numerics.implicit.tangent_adjoint`,
the engines (HMC, NUTS, ADVI), which still take the options of
:class:`~uncertis.numerics.GradientEvaluator`, and a separate account of value
work and gradient work.

Experimental (unreleased; ADR-0373).

References:
    [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-NOCEDAL-WRIGHT-2006,
    Section 8.1].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.forward import Dual
from uncertis.numerics.autodiff.oracle import (
    FiniteDifference,
    GradientCallable,
    GradientEvaluator,
)
from uncertis.numerics.autodiff.products import (
    jacobian_vector_product,
    strict_kinks,
    value_and_vjp,
)
from uncertis.numerics.ode.adjoint import rk4_adjoint_gradient
from uncertis.numerics.ode.event_adjoint import rk4_event_adjoint_gradient
from uncertis.numerics.ode.event_reset import rk4_event_reset_adjoint_gradient

__all__ = [
    "GRADIENT_METHODS",
    "ApproximateGradientError",
    "EvaluatorGradientProvider",
    "ExactOnlyProvider",
    "GradientComparison",
    "GradientProvider",
    "GradientResult",
    "ProductGradientProvider",
    "Rk4AdjointProvider",
    "Rk4EventAdjointProvider",
    "Rk4EventResetAdjointProvider",
    "compare_gradients",
]

GRADIENT_METHODS: tuple[str, ...] = (
    "forward",
    "reverse",
    "adjoint",
    "finite-difference",
    "analytic",
)
"""The values of :attr:`GradientResult.method`."""

_EVALUATOR_LABEL = {
    "autodiff": "forward",
    "reverse": "reverse",
    "finite-difference": "finite-difference",
    "analytic": "analytic",
}
_FD_REASON = (
    "finite differences approximate the derivative with a step; exact_only "
    "requires a derivative of the program that was run"
)


class ApproximateGradientError(ValueError):
    """An approximate gradient was refused under the exact-only policy.

    Attributes:
        route: Name of the route that produced or would produce the
            approximation.
        reason: Why the result is an approximation (for example the text of
            the failure that made an ``"auto"`` evaluator fall back).

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(self, route: str, reason: str) -> None:
        """Store the route and reason and build the message.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        super().__init__(
            f"{route}: an approximate gradient was refused (exact_only): {reason}"
        )
        self.route = route
        self.reason = reason

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __reduce__(self) -> tuple[type[ApproximateGradientError], tuple[str, str]]:
        """Pickle by the two constructor arguments.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return (type(self), (self.route, self.reason))


@dataclass(frozen=True, slots=True)
class GradientResult:
    """A value and gradient with the route, exactness and work behind them.

    Attributes:
        value: The scalar value ``f(x)``.
        gradient: ``grad f(x)``, or ``None`` when ``value`` is not finite and
            the route did not differentiate.
        method: The route that produced the numbers, one of
            :data:`GRADIENT_METHODS`.
        exact: True for a derivative of the program that was run up to
            rounding, or (``"analytic"``) a callable the caller passed as the
            gradient, which is the caller's claim and is not checked. Never
            true for ``"finite-difference"``.
        step: The declared difference step of an approximate result, else
            ``None``; an exact result has no step.
        function_evaluations: Calls of the user function(s) for this request.
        backward_sweeps: Reverse sweeps made for this request.
        requested: What was asked for (for an evaluator, its ``requested``
            attribute), which differs from ``method`` after a fallback.
        fallback_reason: Text of the failure that caused a fallback, or
            ``None``.
        counts: Further named counters of the route, as ``(name, count)``
            pairs.
        exact_note: Why ``exact`` is false although the route differentiates
            (user-supplied derivatives that the library cannot check), or
            ``None``.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation is
        evaluated.

    """

    value: float
    gradient: tuple[float, ...] | None
    method: str
    exact: bool
    step: float | None
    function_evaluations: int
    backward_sweeps: int
    requested: str
    fallback_reason: str | None = None
    counts: tuple[tuple[str, int], ...] = ()
    exact_note: str | None = None

    @_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the label and the consistency of the fields.

        Raises:
            ValueError: For an unknown method, an exact result with a step,
                an exact result whose method is ``"finite-difference"``, a
                negative count, or a step that is not finite and positive.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        if self.method not in GRADIENT_METHODS:
            raise ValueError(
                f"method must be one of {GRADIENT_METHODS}, got {self.method!r}"
            )
        if self.exact and self.step is not None:
            raise ValueError("an exact result has no step")
        if self.exact and self.method == "finite-difference":
            raise ValueError("a finite-difference result cannot be exact")
        if self.step is not None and not (math.isfinite(self.step) and self.step > 0.0):
            raise ValueError("step must be finite and positive")
        if self.function_evaluations < 0 or self.backward_sweeps < 0:
            raise ValueError("counts must be non-negative")
        if self.gradient is not None and not isinstance(self.gradient, tuple):
            raise TypeError("gradient must be a tuple or None")


@runtime_checkable
class GradientProvider(Protocol):
    """What a route must offer to be used as a gradient provider.

    ``runtime_checkable`` checks that the attribute names exist, not their
    signatures or the type of what they return.

    Attributes:
        route: Short text naming the route, used in refusals.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation is
        evaluated.

    """

    route: str

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return the value and gradient at ``x`` with the route's account.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation
            is evaluated.

        """
        ...


class _Counted:
    """Callable wrapper that counts the calls of a function.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    __slots__ = ("_function", "calls")

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.1: object.__init__",
        review="locator_checked",
        relation="background",
    )
    def __init__(self, function: Callable[..., object]) -> None:
        """Store the function and start the count at zero.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self._function = function
        self.calls = 0

    @_source(
        "REF-PYTHON-DATAMODEL",
        where="Python 3.12 data model, Section 3.3.6: object.__call__",
        review="locator_checked",
        relation="background",
    )
    def __call__(self, x: Any) -> object:
        """Count the call and return the function's result unchanged.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self.calls += 1
        return self._function(x)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _scalar(value: object, name: str) -> float:
    """Return ``value`` as a float or raise ``TypeError``.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number")
    return float(value)


_USER_DERIVATIVE_NOTE = (
    "a user-supplied derivative ({names}) enters the sweep; the library cannot "
    "check it, so the result is not reported as exact"
)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _user_derivatives(options: dict[str, Any], names: tuple[str, ...]) -> str | None:
    """Return a note naming the user-supplied derivative options, or ``None``.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    given = [name for name in names if options.get(name) is not None]
    if not given:
        return None
    return _USER_DERIVATIVE_NOTE.format(names=", ".join(given))


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _declared_step(step: float | None) -> float | None:
    """Validate a declared difference step.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    if step is None:
        return None
    declared = _scalar(step, "step")
    if not (math.isfinite(declared) and declared > 0.0):
        raise ValueError("step must be finite and positive")
    return declared


class EvaluatorGradientProvider:
    """Adapter of :class:`~uncertis.numerics.GradientEvaluator`.

    The evaluator is built and called unchanged; the function is wrapped in a
    counter that passes its argument and result through, so the numbers are
    those of the evaluator. The evaluator keeps its own state (a permanent
    switch to finite differences after a fallback); so does this adapter,
    except under ``exact_only``, where a refusal discards the evaluator and
    the next request starts again in the requested mode.

    Args:
        function: Scalar function of a tuple of numbers.
        option: Any option of :data:`~uncertis.numerics.GRADIENT_OPTIONS` or a
            callable analytic gradient.
        finite_difference: ``(f, x) -> grad`` as for the evaluator.
        step: The step the injected difference rule uses, as declared by the
            caller; reported on approximate results.
        exact_only: Refuse approximations. An explicit finite-difference
            option is refused at construction; a fallback of ``"auto"`` or
            ``"auto-reverse"`` is refused when it happens (before the
            difference work; at a point where the float value is not finite
            there is no difference work, and the request is refused after the
            float evaluation). The error carries the fallback reason of that
            request. A refusal is per request: the next request is tried in
            forward or reverse mode again.

    Raises:
        ApproximateGradientError: At construction for an explicit
            finite-difference option under ``exact_only``.
        TypeError, ValueError: As for the evaluator.

    Attributes:
        route: ``"GradientEvaluator(option=...)"``.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-NOCEDAL-WRIGHT-2006,
        Section 8.1].

    """

    __slots__ = (
        "_counter",
        "_evaluator",
        "_exact_only",
        "_option",
        "_rule",
        "_step",
        "route",
    )

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def __init__(
        self,
        function: Callable[..., object],
        option: str | GradientCallable = "auto",
        *,
        finite_difference: FiniteDifference | None = None,
        step: float | None = None,
        exact_only: bool = False,
    ) -> None:
        """Build the evaluator around a counting wrapper of ``function``.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation
            is evaluated.

        """
        if not callable(function):
            raise TypeError("function must be callable")
        self._step = _declared_step(step)
        self._exact_only = bool(exact_only)
        self._counter = _Counted(function)
        label = option if isinstance(option, str) else "analytic"
        self.route = f"GradientEvaluator(option={label!r})"
        rule = finite_difference
        if self._exact_only:
            if option in ("finite-difference", "finite"):
                raise ApproximateGradientError(self.route, _FD_REASON)
            rule = self._refuse
        self._option = option
        self._rule = rule
        self._evaluator = self._build()

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def _build(self) -> GradientEvaluator:
        """Build a fresh evaluator around the counting wrapper.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation
            is evaluated.

        """
        return GradientEvaluator(
            self._counter, self._option, finite_difference=self._rule
        )

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def _refuse(
        self, function: Callable[[tuple[float, ...]], float], x: tuple[float, ...]
    ) -> Sequence[float]:
        """Stand in for the difference rule and refuse under ``exact_only``.

        Raises:
            ApproximateGradientError: Always.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation
            is evaluated.

        """
        reason = self._evaluator.fallback_reason or _FD_REASON
        raise ApproximateGradientError(self.route, reason)

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    @_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return the evaluator's value and gradient with its account.

        Args:
            x: Evaluation point.

        Returns:
            A :class:`GradientResult`; its numbers are those of
            :meth:`GradientEvaluator.value_and_gradient`.

        Raises:
            ApproximateGradientError: Under ``exact_only``, when the
                evaluator would use finite differences.
            AutodiffUnsupportedError: As for the evaluator.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-NOCEDAL-WRIGHT-2006,
            Section 8.1].

        """
        evaluator = self._evaluator
        before = self._counter.calls
        gradient_before = evaluator.gradient_evaluations
        try:
            value, grad = evaluator.value_and_gradient(x)
            method = _EVALUATOR_LABEL[evaluator.method]
            if self._exact_only and method == "finite-difference":
                # a fallback at a point whose value is not finite does no
                # difference work, so the stand-in rule never ran
                raise ApproximateGradientError(
                    self.route, evaluator.fallback_reason or _FD_REASON
                )
        except ApproximateGradientError:
            self._evaluator = self._build()
            raise
        exact = method != "finite-difference"
        sweeps = 1 if method == "reverse" and grad is not None else 0
        return GradientResult(
            value=value,
            gradient=grad,
            method=method,
            exact=exact,
            step=None if exact else self._step,
            function_evaluations=self._counter.calls - before,
            backward_sweeps=sweeps,
            requested=evaluator.requested,
            fallback_reason=evaluator.fallback_reason,
            counts=(
                (
                    "gradient_evaluations",
                    evaluator.gradient_evaluations - gradient_before,
                ),
            ),
        )


class ProductGradientProvider:
    """Gradient of a scalar function from the derivative-product routes.

    ``mode="reverse"`` calls :func:`~uncertis.numerics.value_and_vjp` once
    with the cotangent ``[1.0]`` (one recording, one sweep). ``mode="forward"``
    calls :func:`~uncertis.numerics.jacobian_vector_product` once per
    coordinate with the unit directions (``d`` forward passes, no sweep).

    Args:
        function: Scalar function of a tuple of numbers, written with
            operators and :class:`~uncertis.numerics.admath`.
        mode: ``"reverse"`` or ``"forward"``.
        strict: Run under :func:`~uncertis.numerics.strict_kinks`, so ``abs``
            at 0 and ``hypot`` at the origin raise instead of returning the
            convention "derivative 0".

    Raises:
        TypeError: If ``function`` is not callable.
        ValueError: For an unknown ``mode``.

    Attributes:
        route: ``"derivative products (mode)"``.

    References:
        [EQ-AD-PROD-001], [EQ-AD-REVERSE-001],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("_function", "_mode", "_strict", "route")

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __init__(
        self,
        function: Callable[..., object],
        mode: str = "reverse",
        *,
        strict: bool = False,
    ) -> None:
        """Validate the mode and store the function.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation
            is evaluated.

        """
        if not callable(function):
            raise TypeError("function must be callable")
        if mode not in ("reverse", "forward"):
            raise ValueError("mode must be 'reverse' or 'forward'")
        self._function = function
        self._mode = mode
        self._strict = bool(strict)
        self.route = f"derivative products ({mode})"

    @_equation("EQ-AD-PROD-001")
    @_equation("EQ-AD-REVERSE-001")
    def _run(self, x: Sequence[float]) -> GradientResult:
        """Evaluate by the chosen product route.

        References:
            [EQ-AD-PROD-001], [EQ-AD-REVERSE-001].

        """
        function = self._function

        def vector(v: Any) -> tuple[object]:
            """Return the scalar function as a one-output vector function.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            return (function(v),)

        forward_vector = cast(
            Callable[[tuple[Dual, ...]], Sequence[float | Dual]], vector
        )
        if self._mode == "reverse":
            product = value_and_vjp(vector, x, [1.0])
            return GradientResult(
                value=cast(tuple[float, ...], product.value)[0],
                gradient=product.product,
                method="reverse",
                exact=True,
                step=None,
                function_evaluations=product.function_evaluations,
                backward_sweeps=product.backward_sweeps,
                requested="reverse",
            )
        size = len(x)
        if size == 0:
            raise ValueError("x must be non-empty")
        entries: list[float] = []
        value = math.nan
        calls = 0
        for i in range(size):
            direction = [1.0 if j == i else 0.0 for j in range(size)]
            product = jacobian_vector_product(forward_vector, x, direction)
            value = cast(tuple[float, ...], product.value)[0]
            entries.append(product.product[0])
            calls += product.function_evaluations
        return GradientResult(
            value=value,
            gradient=tuple(entries),
            method="forward",
            exact=True,
            step=None,
            function_evaluations=calls,
            backward_sweeps=0,
            requested="forward",
        )

    @_equation("EQ-AD-PROD-001")
    @_equation("EQ-AD-REVERSE-001")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return the value and gradient by the chosen product route.

        Args:
            x: Finite evaluation point (a non-empty sequence).

        Returns:
            A :class:`GradientResult` with ``method`` ``"reverse"`` or
            ``"forward"``, exact, and the counts of the product records.

        Raises:
            ValueError: For an empty or non-finite point.
            AutodiffUnsupportedError: If the function does not support the
                variables of the route.
            NonDifferentiableError: Under ``strict``, at a kink.

        Equation:
            [EQ-AD-PROD-001], [EQ-AD-REVERSE-001].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        if self._strict:
            with strict_kinks():
                return self._run(x)
        return self._run(x)


class Rk4AdjointProvider:
    """Objective and gradient of the discrete RK4 flow by the adjoint sweep.

    The point ``x`` of :meth:`value_and_grad` is the parameter vector
    ``theta``; everything else is fixed at construction and passed unchanged
    to :func:`~uncertis.numerics.rk4_adjoint_gradient`.

    Args:
        rhs: ``f(t, x, theta)``.
        y0: Initial state.
        step: Fixed step ``h``.
        steps: Number of steps ``N``.
        **options: Other keyword arguments of
            :func:`~uncertis.numerics.rk4_adjoint_gradient` (``terminal_cost``,
            ``running_cost``, ``observations``, ``checkpoint_interval``, ...).

    Attributes:
        route: ``"rk4_adjoint_gradient"``.

    References:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("_options", "_rhs", "_step", "_steps", "_y0", "route")

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __init__(
        self,
        rhs: Callable[..., Sequence[Any]],
        y0: Sequence[float],
        *,
        step: float,
        steps: int,
        **options: Any,
    ) -> None:
        """Store the fixed arguments; they are validated by each call.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation
            is evaluated.

        """
        self._rhs = rhs
        self._y0 = y0
        self._step = step
        self._steps = steps
        self._options = dict(options)
        self.route = "rk4_adjoint_gradient"

    @_equation("EQ-NUM-ODE-007")
    @_equation("EQ-NUM-ODE-008")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return ``Q(theta)`` and ``dQ/dtheta`` for ``theta = x``.

        Args:
            x: Parameter vector.

        Returns:
            A :class:`GradientResult` with ``method="adjoint"``, exact (the
            derivative of the discrete objective; not exact, with an
            ``exact_note``, when ``vjp_y`` or ``vjp_theta`` is supplied),
            one backward sweep,
            ``function_evaluations`` the plain right-hand-side and cost
            evaluations, and ``counts`` with the vector-Jacobian and cost
            gradient evaluations.

        Raises:
            ValueError, TypeError, AutodiffUnsupportedError: As for
                :func:`~uncertis.numerics.rk4_adjoint_gradient`.

        Equation:
            [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        note = _user_derivatives(self._options, ("vjp_y", "vjp_theta"))
        record = rk4_adjoint_gradient(
            self._rhs,
            x,
            self._y0,
            step=self._step,
            steps=self._steps,
            **self._options,
        )
        return GradientResult(
            value=record.objective,
            gradient=record.gradient,
            method="adjoint",
            exact=note is None,
            step=None,
            function_evaluations=record.rhs_evaluations + record.cost_evaluations,
            backward_sweeps=1,
            requested="adjoint",
            exact_note=note,
            counts=(
                ("rhs_evaluations", record.rhs_evaluations),
                ("cost_evaluations", record.cost_evaluations),
                ("vjp_evaluations", record.vjp_evaluations),
                ("cost_gradient_evaluations", record.cost_gradient_evaluations),
            ),
        )


class Rk4EventAdjointProvider:
    """Cost at the terminal event of the RK4 flow and its adjoint gradient.

    The point ``x`` of :meth:`value_and_grad` is the parameter vector
    ``theta``; everything else is fixed at construction and passed unchanged
    to :func:`~uncertis.numerics.rk4_event_adjoint_gradient`.

    Args:
        rhs: ``f(t, x, theta)``.
        event: ``g(t, x, theta)``.
        cost: ``phi(t, x, theta)`` at the event.
        y0: Initial state.
        step: Fixed step ``h``.
        **options: Other keyword arguments of
            :func:`~uncertis.numerics.rk4_event_adjoint_gradient`
            (``max_steps``, ``checkpoint_interval``, tolerances, ...).

    Attributes:
        route: ``"rk4_event_adjoint_gradient"``.

    References:
        [EQ-NUM-ODE-009], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("_cost", "_event", "_options", "_rhs", "_step", "_y0", "route")

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __init__(
        self,
        rhs: Callable[..., Sequence[Any]],
        event: Callable[..., Any],
        cost: Callable[..., Any],
        y0: Sequence[float],
        *,
        step: float,
        **options: Any,
    ) -> None:
        """Store the fixed arguments; they are validated by each call.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation
            is evaluated.

        """
        self._rhs = rhs
        self._event = event
        self._cost = cost
        self._y0 = y0
        self._step = step
        self._options = dict(options)
        self.route = "rk4_event_adjoint_gradient"

    @_equation("EQ-NUM-ODE-009")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return ``J(theta)`` and ``dJ/dtheta`` for ``theta = x``.

        Args:
            x: Parameter vector.

        Returns:
            A :class:`GradientResult` with ``method="adjoint"``, exact (the
            derivative of the located event of the discrete flow; not exact,
            with an ``exact_note``, when ``vjp_y``, ``vjp_theta`` or
            ``event_gradient`` is supplied), one backward sweep,
            ``function_evaluations`` the plain right-hand-side
            and event evaluations, and ``counts`` with the vector-Jacobian
            evaluations.

        Raises:
            ValueError, TypeError, AutodiffUnsupportedError: As for
                :func:`~uncertis.numerics.rk4_event_adjoint_gradient`,
                including the refusal of a grazing or non-transversal event.

        Equation:
            [EQ-NUM-ODE-009].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        note = _user_derivatives(
            self._options, ("vjp_y", "vjp_theta", "event_gradient")
        )
        record = rk4_event_adjoint_gradient(
            self._rhs,
            self._event,
            self._cost,
            x,
            self._y0,
            step=self._step,
            **self._options,
        )
        return GradientResult(
            value=record.objective,
            gradient=record.gradient,
            method="adjoint",
            exact=note is None,
            step=None,
            function_evaluations=record.rhs_evaluations + record.event_evaluations,
            backward_sweeps=1,
            requested="adjoint",
            exact_note=note,
            counts=(
                ("rhs_evaluations", record.rhs_evaluations),
                ("event_evaluations", record.event_evaluations),
                ("vjp_evaluations", record.vjp_evaluations),
            ),
        )


class Rk4EventResetAdjointProvider:
    """Terminal cost after one reset at an event and its adjoint gradient.

    The point ``x`` of :meth:`value_and_grad` is the parameter vector
    ``theta``; everything else is fixed at construction and passed unchanged
    to :func:`~uncertis.numerics.rk4_event_reset_adjoint_gradient`. The route
    takes no user derivatives (the run after the reset is differentiated with
    ``t*`` as a parameter, which the user vector-Jacobian products of the other
    adjoint routes cannot express), so the result is always exact: the
    derivative of the discrete object of that function.

    Args:
        rhs: ``f(t, x, theta)``.
        event: ``g(t, x, theta)``.
        reset: ``R(t, x, theta)``.
        cost: ``psi(x, theta)`` at the final time.
        y0: Initial state.
        step: Fixed step ``h`` before the reset.
        final_time: The final time ``T``.
        **options: Other keyword arguments of
            :func:`~uncertis.numerics.rk4_event_reset_adjoint_gradient`
            (``after_steps``, ``max_steps``, ``checkpoint_interval``,
            tolerances, ...).

    Attributes:
        route: ``"rk4_event_reset_adjoint_gradient"``.

    References:
        [EQ-NUM-ODE-010], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = (
        "_cost",
        "_event",
        "_final_time",
        "_options",
        "_reset",
        "_rhs",
        "_step",
        "_y0",
        "route",
    )

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __init__(
        self,
        rhs: Callable[..., Sequence[Any]],
        event: Callable[..., Any],
        reset: Callable[..., Sequence[Any]],
        cost: Callable[..., Any],
        y0: Sequence[float],
        *,
        step: float,
        final_time: float,
        **options: Any,
    ) -> None:
        """Store the fixed arguments; they are validated by each call.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation
            is evaluated.

        """
        self._rhs = rhs
        self._event = event
        self._reset = reset
        self._cost = cost
        self._y0 = y0
        self._step = step
        self._final_time = final_time
        self._options = dict(options)
        self.route = "rk4_event_reset_adjoint_gradient"

    @_equation("EQ-NUM-ODE-010")
    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return ``J(theta)`` and ``dJ/dtheta`` for ``theta = x``.

        Args:
            x: Parameter vector.

        Returns:
            A :class:`GradientResult` with ``method="adjoint"``, exact (the
            derivative of the discrete object with the reset), one backward
            pass in time (two checkpointed segments, after the reset and
            before the event, and one tape sweep of the reset map),
            ``function_evaluations`` the plain right-hand-side and
            event evaluations, and ``counts`` with the vector-Jacobian
            evaluations and the steps before and after the reset.

        Raises:
            ValueError, TypeError, AutodiffUnsupportedError: As for
                :func:`~uncertis.numerics.rk4_event_reset_adjoint_gradient`,
                including :class:`~uncertis.numerics.EventResetError` for a
                second event, an immediate re-crossing, no event before the
                final time or an event at it.

        Equation:
            [EQ-NUM-ODE-010].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
        record = rk4_event_reset_adjoint_gradient(
            self._rhs,
            self._event,
            self._reset,
            self._cost,
            x,
            self._y0,
            step=self._step,
            final_time=self._final_time,
            **self._options,
        )
        return GradientResult(
            value=record.objective,
            gradient=record.gradient,
            method="adjoint",
            exact=True,
            step=None,
            function_evaluations=record.rhs_evaluations + record.event_evaluations,
            backward_sweeps=1,
            requested="adjoint",
            exact_note=None,
            counts=(
                ("rhs_evaluations", record.rhs_evaluations),
                ("event_evaluations", record.event_evaluations),
                ("vjp_evaluations", record.vjp_evaluations),
                ("steps_before", record.steps_before),
                ("steps_after", record.steps_after),
            ),
        )


class ExactOnlyProvider:
    """Wrap any provider and refuse an approximate result.

    The wrapped provider runs first; its result is returned unchanged when
    ``exact`` is true and refused otherwise, so the work of an approximation
    is done and discarded (use ``exact_only=True`` of
    :class:`EvaluatorGradientProvider` to avoid that for the evaluator).

    Args:
        provider: Any object that satisfies :class:`GradientProvider`.

    Raises:
        TypeError: If ``provider`` does not satisfy the protocol.

    Attributes:
        route: ``"exact-only <route of the wrapped provider>"``.

    References:
        [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation is
        evaluated.

    """

    __slots__ = ("_provider", "route")

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __init__(self, provider: GradientProvider) -> None:
        """Store the provider after checking the protocol.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation
            is evaluated.

        """
        if not isinstance(provider, GradientProvider):
            raise TypeError("provider must satisfy GradientProvider")
        self._provider = provider
        self.route = f"exact-only {provider.route}"

    @_source("REF-GRIEWANK-WALTHER-2008", where="Chapter 3", relation="background")
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return the wrapped result if it is exact, else refuse it.

        Args:
            x: Evaluation point.

        Returns:
            The wrapped provider's :class:`GradientResult`, unchanged.

        Raises:
            ApproximateGradientError: If the result is not exact, or its
                method is ``"finite-difference"`` whatever ``exact`` says; the
                reason is the fallback reason, else the note on why it is not
                exact (user-supplied adjoint derivatives), else the method and
                the declared step.
            TypeError: If the provider does not return a
                :class:`GradientResult`.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation
            is evaluated.

        """
        result = self._provider.value_and_grad(x)
        if not isinstance(result, GradientResult):
            raise TypeError("the provider must return a GradientResult")
        if not result.exact or result.method == "finite-difference":
            reason = (
                result.fallback_reason
                or result.exact_note
                or (
                    f"method {result.method!r} is an approximation"
                    + (f" with step {result.step!r}" if result.step is not None else "")
                )
            )
            raise ApproximateGradientError(self._provider.route, reason)
        return result


@dataclass(frozen=True, slots=True)
class GradientComparison:
    """Largest relative differences between two providers' gradients.

    Attributes:
        routes: The ``route`` of the two providers.
        methods: For every point (skipped ones included), the ``method`` each
            provider reported, so a fallback at a later point is visible.
        points: The points, as tuples of floats.
        per_point: For each point, the relative difference of every
            coordinate, or ``None`` for a point skipped because both values
            were not finite.
        per_coordinate: The largest relative difference of each coordinate
            over the compared points.
        max_relative: The largest of ``per_coordinate``.
        worst_point: Index of the point holding ``max_relative``.
        worst_coordinate: Coordinate holding ``max_relative``.
        skipped_points: Number of skipped points.
        floor: The absolute floor of the denominator.
        value_differences: ``|value_a - value_b|`` at each point.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No mathematical equation is
        evaluated here beyond the relative difference defined at
        :func:`compare_gradients`.

    """

    routes: tuple[str, str]
    methods: tuple[tuple[str, str], ...]
    points: tuple[tuple[float, ...], ...]
    per_point: tuple[tuple[float, ...] | None, ...]
    per_coordinate: tuple[float, ...]
    max_relative: float
    worst_point: int
    worst_coordinate: int
    skipped_points: int
    floor: float
    value_differences: tuple[float, ...]

    @_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
    def agrees(self, tolerance: float) -> bool:
        """Return whether every compared coordinate is within ``tolerance``.

        Args:
            tolerance: Non-negative relative tolerance.

        Returns:
            ``max_relative <= tolerance``.

        Raises:
            ValueError: If ``tolerance`` is negative or not a number.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No mathematical equation
            is evaluated.

        """
        limit = _scalar(tolerance, "tolerance")
        if math.isnan(limit) or limit < 0.0:
            raise ValueError("tolerance must be non-negative")
        return self.max_relative <= limit


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _relative(a: float, b: float, floor: float) -> float:
    """Return ``|a - b| / max(|a|, |b|, floor)`` without NaN or overflow.

    A NaN entry, an infinity against anything but an infinity of the same
    sign, and an infinity against its negative give ``inf`` (disagreement);
    equal entries, infinities of the same sign included, give 0. The entries
    are divided by the scale before they are subtracted, so ``1e308`` against
    ``-1e308`` gives 2, not ``inf`` from an overflowing difference.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. Classical definition of a
        relative difference, not read.

    """
    if math.isnan(a) or math.isnan(b):
        return math.inf
    if a == b:
        return 0.0
    if math.isinf(a) or math.isinf(b):
        return math.inf
    scale = max(math.fabs(a), math.fabs(b), floor)
    return math.fabs(a / scale - b / scale)


@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1",
    review="pending",
    relation="background",
    note=(
        "Section 8.1 explains finite differences. No matching two-provider"
        " comparison or tolerance rule was located."
    ),
)
@_scientific_method(
    "uncertis.compare_gradients", operation="numerics.gradient.gradient_agreement"
)
def compare_gradients(
    first: GradientProvider,
    second: GradientProvider,
    points: Sequence[Sequence[float]],
    *,
    floor: float = 0.0,
) -> GradientComparison:
    """Compare two providers' gradients of the same function at given points.

    For every point both providers are evaluated and, for each coordinate
    ``i``, the relative difference ``|a_i - b_i| / max(|a_i|, |b_i|, floor)``
    is formed (0 when ``a_i == b_i``). The result gives the largest value of
    each coordinate over the points. A point where exactly one provider
    returns no gradient (its value is not finite) has relative difference
    ``inf`` in every coordinate; a point where neither does is skipped. A NaN
    entry, an infinite entry against a finite one, and infinities of opposite
    sign are disagreement (``inf``); infinities of the same sign are agreement
    (0), because both routes report the same overflow. The difference is
    formed after dividing by the scale, so it does not overflow.

    Args:
        first: A provider.
        second: A provider for the same function.
        points: Non-empty sequence of evaluation points of one dimension.
        floor: Non-negative absolute floor of the denominator, for gradients
            whose true entry is zero (default 0: a zero against a non-zero
            entry is a relative difference of 1).

    Returns:
        A :class:`GradientComparison`.

    Raises:
        TypeError: If an argument is not a provider or ``points`` is not a
            sequence of sequences.
        ValueError: If ``points`` is empty, the points differ in dimension,
            ``floor`` is negative or not finite, a gradient has the wrong
            length, or no point has a finite value.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. The relative difference is
        classical, not read.

    """
    for provider in (first, second):
        if not isinstance(provider, GradientProvider):
            raise TypeError("both arguments must satisfy GradientProvider")
    if isinstance(points, str | bytes) or not isinstance(points, Sequence):
        raise TypeError("points must be a sequence of points")
    lower = _scalar(floor, "floor")
    if not math.isfinite(lower) or lower < 0.0:
        raise ValueError("floor must be finite and non-negative")
    if not points:
        raise ValueError("points must be non-empty")
    grid = tuple(tuple(_scalar(v, "point entry") for v in p) for p in points)
    size = len(grid[0])
    if size == 0 or any(len(p) != size for p in grid):
        raise ValueError("points must be non-empty and of one dimension")
    rows: list[tuple[float, ...] | None] = []
    differences: list[float] = []
    methods: list[tuple[str, str]] = []
    for point in grid:
        one = first.value_and_grad(point)
        two = second.value_and_grad(point)
        methods.append((one.method, two.method))
        differences.append(
            0.0 if one.value == two.value else math.fabs(one.value - two.value)
        )
        if one.gradient is None and two.gradient is None:
            rows.append(None)
            continue
        if one.gradient is None or two.gradient is None:
            rows.append((math.inf,) * size)
            continue
        if len(one.gradient) != size or len(two.gradient) != size:
            raise ValueError("a gradient does not match the dimension of the point")
        rows.append(
            tuple(
                _relative(a, b, lower)
                for a, b in zip(one.gradient, two.gradient, strict=True)
            )
        )
    kept = [row for row in rows if row is not None]
    if not kept:
        raise ValueError("no point with a finite value was compared")
    per_coordinate = tuple(max(row[i] for row in kept) for i in range(size))
    # no entry is NaN (see _relative), so the maximum and the search are safe
    worst = max(per_coordinate)
    worst_coordinate = per_coordinate.index(worst)
    worst_point = -1
    for index, row in enumerate(rows):
        if row is not None and row[worst_coordinate] == worst:
            worst_point = index
            break
    return GradientComparison(
        routes=(first.route, second.route),
        methods=tuple(methods),
        points=grid,
        per_point=tuple(rows),
        per_coordinate=per_coordinate,
        max_relative=worst,
        worst_point=worst_point,
        worst_coordinate=worst_coordinate,
        skipped_points=len(rows) - len(kept),
        floor=lower,
        value_differences=tuple(differences),
    )
