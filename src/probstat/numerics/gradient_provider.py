"""One typed protocol for the routes that return a value and a gradient.

The library reaches a gradient by several routes that do not share a return
type: :class:`~probstat.numerics.GradientEvaluator` (a tuple, with the method
kept as mutable state), the derivative products of
:mod:`probstat.numerics.derivative_products` (a
:class:`~probstat.numerics.DerivativeProduct`), and the two adjoint sweeps of
the fixed-step RK4 flow (:class:`~probstat.numerics.AdjointGradient` and
:class:`~probstat.numerics.EventAdjointGradient`). This module adds one
protocol, :class:`GradientProvider`, and thin adapters that make each of those
routes satisfy it. No wrapped function changes its result or signature: an
adapter calls the route unchanged and reads what it returned.

A provider returns a :class:`GradientResult`:

``value`` and ``gradient``
    The scalar value and its gradient as a tuple of floats. The gradient is
    ``None`` when the value is not finite and the route skipped the derivative
    work, as :meth:`GradientEvaluator.value_and_gradient` does.
``method``
    The route that actually ran, one of :data:`GRADIENT_METHODS`:
    ``"forward"``, ``"reverse"``, ``"adjoint"``, ``"finite-difference"`` or
    ``"analytic"``. For a request that fell back (``"auto"``), this is the
    method that produced the numbers and ``requested`` and
    ``fallback_reason`` say what was asked and why it changed.
``exact`` and ``step``
    ``exact`` is true when the result is the derivative of the program that
    was run, up to rounding (forward, reverse, adjoint), or a gradient the
    caller supplied and declared exact (``"analytic"``; the library cannot
    check it). It is false for finite differences, and then ``step`` is the
    step the caller declared for the injected difference rule, or ``None``
    when none was declared (the adapter cannot read the step of a callable it
    did not write).
``function_evaluations`` and ``backward_sweeps``
    The calls of the user function made for this one request (every call of a
    wrapped function counts, a failed trial included) and the reverse sweeps.
    For the adjoint routes ``function_evaluations`` is the plain evaluations
    of the right-hand side and of the cost (or event) functions, and
    ``counts`` holds the remaining counters of the underlying record.

Strict policy
    A consumer that must not receive an approximation uses
    ``exact_only=True`` on :class:`EvaluatorGradientProvider` or wraps any
    provider in :class:`ExactOnlyProvider`. An approximate result is then
    refused with :class:`ApproximateGradientError`, which names the route and
    the reason. The evaluator provider refuses before the finite-difference
    work is done; the generic wrapper refuses after the wrapped provider has
    returned (the work is done and discarded).

Cross-check
    :func:`compare_gradients` evaluates two providers at the same points and
    reports, per coordinate, the largest relative difference
    ``|a - b| / max(|a|, |b|, floor)``. It is a diagnostic: agreement between
    two routes does not prove either is right when they share a primitive.

Assumptions:
    The wrapped function is a scalar function of a tuple of numbers; forward
    and reverse routes need it written with operators and
    :class:`~probstat.numerics.admath`. ``exact`` states the kind of route,
    not an error bound: a function that is not differentiable at the point
    still returns the convention of the route (see
    :func:`~probstat.numerics.strict_kinks`).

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
:class:`~probstat.numerics.DerivativeProduct`), vector-valued functions, the
implicit-function adjoints of :mod:`probstat.numerics.implicit_derivatives`,
and the engines (HMC, NUTS, ADVI), which still take the options of
:class:`~probstat.numerics.GradientEvaluator`.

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

from .autodiff import Dual
from .derivative_products import (
    jacobian_vector_product,
    strict_kinks,
    value_and_vjp,
)
from .gradient_oracle import (
    FiniteDifference,
    GradientCallable,
    GradientEvaluator,
)
from .ode_adjoint import rk4_adjoint_gradient
from .ode_event_adjoint import rk4_event_adjoint_gradient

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
            rounding, or a gradient declared exact by the caller.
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

    def __post_init__(self) -> None:
        """Validate the label and the consistency of the fields.

        Raises:
            ValueError: For an unknown method, an exact result with a step,
                a negative count, or a step that is not finite and positive.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        if self.method not in GRADIENT_METHODS:
            raise ValueError(
                f"method must be one of {GRADIENT_METHODS}, got {self.method!r}"
            )
        if self.exact and self.step is not None:
            raise ValueError("an exact result has no step")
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

    def __init__(self, function: Callable[..., object]) -> None:
        """Store the function and start the count at zero.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self._function = function
        self.calls = 0

    def __call__(self, x: Any) -> object:
        """Count the call and return the function's result unchanged.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self.calls += 1
        return self._function(x)


def _scalar(value: object, name: str) -> float:
    """Return ``value`` as a float or raise ``TypeError``.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number")
    return float(value)


def _declared_step(step: float | None) -> float | None:
    """Validate a declared difference step.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    if step is None:
        return None
    declared = _scalar(step, "step")
    if not (math.isfinite(declared) and declared > 0.0):
        raise ValueError("step must be finite and positive")
    return declared


class EvaluatorGradientProvider:
    """Adapter of :class:`~probstat.numerics.GradientEvaluator`.

    The evaluator is built and called unchanged; the function is wrapped in a
    counter that passes its argument and result through, so the numbers are
    those of the evaluator. The evaluator keeps its own state (a permanent
    switch to finite differences after a fallback); so does this adapter.

    Args:
        function: Scalar function of a tuple of numbers.
        option: Any option of :data:`~probstat.numerics.GRADIENT_OPTIONS` or a
            callable analytic gradient.
        finite_difference: ``(f, x) -> grad`` as for the evaluator.
        step: The step the injected difference rule uses, as declared by the
            caller; reported on approximate results.
        exact_only: Refuse approximations. An explicit finite-difference
            option is refused at construction; a fallback of ``"auto"`` or
            ``"auto-reverse"`` is refused when it happens, before the
            difference work, and the evaluator keeps its fallback reason.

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

    __slots__ = ("_counter", "_evaluator", "_exact_only", "_step", "route")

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
        self._evaluator = GradientEvaluator(
            self._counter, option, finite_difference=rule
        )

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
        value, grad = evaluator.value_and_gradient(x)
        method = _EVALUATOR_LABEL[evaluator.method]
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

    ``mode="reverse"`` calls :func:`~probstat.numerics.value_and_vjp` once
    with the cotangent ``[1.0]`` (one recording, one sweep). ``mode="forward"``
    calls :func:`~probstat.numerics.jacobian_vector_product` once per
    coordinate with the unit directions (``d`` forward passes, no sweep).

    Args:
        function: Scalar function of a tuple of numbers, written with
            operators and :class:`~probstat.numerics.admath`.
        mode: ``"reverse"`` or ``"forward"``.
        strict: Run under :func:`~probstat.numerics.strict_kinks`, so ``abs``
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

    def __init__(
        self,
        function: Callable[..., object],
        mode: str = "reverse",
        *,
        strict: bool = False,
    ) -> None:
        """Validate the mode and store the function.

        References:
            Project validation policy [REF-PROBSTAT-VALIDATION]. No equation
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
    to :func:`~probstat.numerics.rk4_adjoint_gradient`.

    Args:
        rhs: ``f(t, x, theta)``.
        y0: Initial state.
        step: Fixed step ``h``.
        steps: Number of steps ``N``.
        **options: Other keyword arguments of
            :func:`~probstat.numerics.rk4_adjoint_gradient` (``terminal_cost``,
            ``running_cost``, ``observations``, ``checkpoint_interval``, ...).

    Attributes:
        route: ``"rk4_adjoint_gradient"``.

    References:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("_options", "_rhs", "_step", "_steps", "_y0", "route")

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
            Project validation policy [REF-PROBSTAT-VALIDATION]. No equation
            is evaluated.

        """
        self._rhs = rhs
        self._y0 = y0
        self._step = step
        self._steps = steps
        self._options = dict(options)
        self.route = "rk4_adjoint_gradient"

    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return ``Q(theta)`` and ``dQ/dtheta`` for ``theta = x``.

        Args:
            x: Parameter vector.

        Returns:
            A :class:`GradientResult` with ``method="adjoint"``, exact (the
            derivative of the discrete objective), one backward sweep,
            ``function_evaluations`` the plain right-hand-side and cost
            evaluations, and ``counts`` with the vector-Jacobian and cost
            gradient evaluations.

        Raises:
            ValueError, TypeError, AutodiffUnsupportedError: As for
                :func:`~probstat.numerics.rk4_adjoint_gradient`.

        Equation:
            [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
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
            exact=True,
            step=None,
            function_evaluations=record.rhs_evaluations + record.cost_evaluations,
            backward_sweeps=1,
            requested="adjoint",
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
    to :func:`~probstat.numerics.rk4_event_adjoint_gradient`.

    Args:
        rhs: ``f(t, x, theta)``.
        event: ``g(t, x, theta)``.
        cost: ``phi(t, x, theta)`` at the event.
        y0: Initial state.
        step: Fixed step ``h``.
        **options: Other keyword arguments of
            :func:`~probstat.numerics.rk4_event_adjoint_gradient`
            (``max_steps``, ``checkpoint_interval``, tolerances, ...).

    Attributes:
        route: ``"rk4_event_adjoint_gradient"``.

    References:
        [EQ-NUM-ODE-009], [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("_cost", "_event", "_options", "_rhs", "_step", "_y0", "route")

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
            Project validation policy [REF-PROBSTAT-VALIDATION]. No equation
            is evaluated.

        """
        self._rhs = rhs
        self._event = event
        self._cost = cost
        self._y0 = y0
        self._step = step
        self._options = dict(options)
        self.route = "rk4_event_adjoint_gradient"

    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return ``J(theta)`` and ``dJ/dtheta`` for ``theta = x``.

        Args:
            x: Parameter vector.

        Returns:
            A :class:`GradientResult` with ``method="adjoint"``, exact (the
            derivative of the located event of the discrete flow), one
            backward sweep, ``function_evaluations`` the plain right-hand-side
            and event evaluations, and ``counts`` with the vector-Jacobian
            evaluations.

        Raises:
            ValueError, TypeError, AutodiffUnsupportedError: As for
                :func:`~probstat.numerics.rk4_event_adjoint_gradient`,
                including the refusal of a grazing or non-transversal event.

        Equation:
            [EQ-NUM-ODE-009].

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3].

        """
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
            exact=True,
            step=None,
            function_evaluations=record.rhs_evaluations + record.event_evaluations,
            backward_sweeps=1,
            requested="adjoint",
            counts=(
                ("rhs_evaluations", record.rhs_evaluations),
                ("event_evaluations", record.event_evaluations),
                ("vjp_evaluations", record.vjp_evaluations),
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

    def __init__(self, provider: GradientProvider) -> None:
        """Store the provider after checking the protocol.

        References:
            Project validation policy [REF-PROBSTAT-VALIDATION]. No equation
            is evaluated.

        """
        if not isinstance(provider, GradientProvider):
            raise TypeError("provider must satisfy GradientProvider")
        self._provider = provider
        self.route = f"exact-only {provider.route}"

    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return the wrapped result if it is exact, else refuse it.

        Args:
            x: Evaluation point.

        Returns:
            The wrapped provider's :class:`GradientResult`, unchanged.

        Raises:
            ApproximateGradientError: If the result is not exact; the reason
                is the fallback reason when there is one, else the method and
                the declared step.

        References:
            [REF-GRIEWANK-WALTHER-2008, Chapter 3]. No mathematical equation
            is evaluated.

        """
        result = self._provider.value_and_grad(x)
        if not result.exact:
            reason = result.fallback_reason or (
                f"method {result.method!r} is an approximation"
                + (f" with step {result.step!r}" if result.step is not None else "")
            )
            raise ApproximateGradientError(self._provider.route, reason)
        return result


@dataclass(frozen=True, slots=True)
class GradientComparison:
    """Largest relative differences between two providers' gradients.

    Attributes:
        routes: The ``route`` of the two providers.
        methods: The ``method`` each reported at the first compared point.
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
    methods: tuple[str, str]
    points: tuple[tuple[float, ...], ...]
    per_point: tuple[tuple[float, ...] | None, ...]
    per_coordinate: tuple[float, ...]
    max_relative: float
    worst_point: int
    worst_coordinate: int
    skipped_points: int
    floor: float
    value_differences: tuple[float, ...]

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


def _relative(a: float, b: float, floor: float) -> float:
    """Return ``|a - b| / max(|a|, |b|, floor)`` with ``0`` for ``0 / 0``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. Classical definition of a
        relative difference, not read.

    """
    if a == b:
        return 0.0
    scale = max(math.fabs(a), math.fabs(b), floor)
    return math.fabs(a - b) / scale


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
    ``inf`` in every coordinate; a point where neither does is skipped.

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
    methods: tuple[str, str] | None = None
    for point in grid:
        one = first.value_and_grad(point)
        two = second.value_and_grad(point)
        if methods is None:
            methods = (one.method, two.method)
        differences.append(math.fabs(one.value - two.value))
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
    if not kept or methods is None:
        raise ValueError("no point with a finite value was compared")
    per_coordinate = tuple(max(row[i] for row in kept) for i in range(size))
    worst = max(per_coordinate)
    worst_coordinate = per_coordinate.index(worst)
    worst_point = next(
        index
        for index, row in enumerate(rows)
        if row is not None and row[worst_coordinate] == worst
    )
    return GradientComparison(
        routes=(first.route, second.route),
        methods=methods,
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
