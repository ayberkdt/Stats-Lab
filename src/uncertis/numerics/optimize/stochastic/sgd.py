"""Stochastic gradient descent, projected SGD and Polyak-Ruppert averaging.

:func:`sgd_minimize` runs the iteration ``x_{k+1} = P(x_k - alpha_k g_k)`` of
[EQ-OPT-SGD-001] on a stochastic objective with the same calling convention as
:func:`~uncertis.numerics.optimize.adam_minimize`: the objective receives the
current iterate and the child stream ``("sgd", k)`` of the seed and returns
``(loss, gradient)``. The module adds what Adam does not offer: a plain or
heavy-ball step, a step schedule that can satisfy the Robbins-Monro
conditions, a Euclidean projection onto a box or onto any set with a
projection callback, and an average of the final iterates (or of all of
them) next to the last iterate.

What the result does and does not say. A stochastic run has no residual that certifies a
minimum, so ``converged`` is always ``False`` and ``status`` is ``"max_iterations"``
(the iteration budget was spent) or ``"nonfinite"`` (a loss or gradient was not finite
and ``on_nonfinite="stop"`` was chosen). The Robbins-Monro conditions (the step sums
diverge and the sums of squares converge) are typical hypotheses of convergence
statements, not sufficient by themselves, and nothing here proves convergence for a
given problem; judge the averaged iterate with an independent validation sample (see
:mod:`uncertis.numerics.optimize.stochastic.sample_average`). The momentum update and
the way it treats a projection are choices of this module and carry no convergence
claim.

Experimental (unreleased; ADR-0390).

References:
    [EQ-OPT-SGD-001], [EQ-OPT-SGD-002], [REF-POLYAK-JUDITSKY-1992].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream
from uncertis.numerics.optimize.convex.proximal import project_box
from uncertis.numerics.optimize.stochastic.adam import StochasticObjective

__all__ = [
    "PowerDecayStep",
    "SGDResult",
    "box_gradient_mapping",
    "sgd_minimize",
]

StepSize = float | Callable[[int], float]
Projection = Callable[[tuple[float, ...]], Sequence[float]]


@dataclass(frozen=True, slots=True)
class SGDResult:
    """Outcome of :func:`sgd_minimize`.

    Args:
        x: Reported parameters: the Polyak-Ruppert average when averaging was
            requested, otherwise the final iterate.
        final_iterate: Parameters after the last completed update.
        averaged_iterate: The average of the averaged iterates, or ``None``
            when ``tail_fraction`` was 0 or the run stopped (non-finite
            status) before the first iterate of the averaging window; ``x`` is
            then the final iterate although averaging was requested.
        losses: Loss estimate at every evaluated iterate (before its update).
        iterations: Completed updates.
        gradient_evaluations: Calls of the objective, including a call whose
            loss or gradient was not finite.
        averaged_over: Number of iterates in the reported average (1 without
            averaging).
        projected_steps: Updates in which the projection moved the point.
        nonfinite_steps: 1 if the run stopped on a non-finite loss or
            gradient, else 0.
        status: ``"max_iterations"`` or ``"nonfinite"``.
        stop_reason: Human-readable reason for stopping.
        converged: Always ``False``: a stochastic run carries no certificate.

    References:
        [EQ-OPT-SGD-001]. No further equation is evaluated.

    """

    x: tuple[float, ...]
    final_iterate: tuple[float, ...]
    averaged_iterate: tuple[float, ...] | None
    losses: tuple[float, ...]
    iterations: int
    gradient_evaluations: int
    averaged_over: int
    projected_steps: int
    nonfinite_steps: int
    status: str
    stop_reason: str
    converged: bool

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def smoothed_loss(self, window: int = 50) -> float:
        """Return the mean loss over the last ``window`` evaluated iterates.

        Args:
            window: Positive number of trailing iterates.

        Returns:
            Mean of the trailing loss estimates.

        Raises:
            ValueError: If ``window`` is not a positive integer or no loss was
                recorded.

        References:
            Project reporting policy [REF-UNCERTIS-REPORTING].
            No mathematical equation is evaluated.

        """
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError("window must be a positive integer")
        if not self.losses:
            raise ValueError("no loss was recorded")
        tail = self.losses[-window:]
        return math.fsum(tail) / len(tail)


@dataclass(frozen=True, slots=True)
class PowerDecayStep:
    """Step schedule ``alpha_k = scale / (k + offset) ** power``.

    For ``power`` in ``(1/2, 1]`` the steps satisfy ``sum alpha_k = infinity``
    and ``sum alpha_k^2 < infinity`` (derived here: compare with the
    ``p``-series, which diverges for ``p <= 1`` and converges for ``p > 1``,
    here ``p = power`` and ``p = 2 power``). For ``power = 0`` the step is
    constant; for ``power`` in ``(0, 1/2]`` the squares do not sum.

    Args:
        scale: Positive finite numerator.
        offset: Non-negative finite offset added to the iteration number.
        power: Exponent in ``[0, 1]``.

    References:
        [EQ-OPT-SGD-001].

    """

    scale: float
    offset: float = 0.0
    power: float = 1.0

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate the three parameters.

        Raises:
            ValueError: If a parameter is out of range or not finite.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION].
            No mathematical equation is evaluated.

        """
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("scale must be positive and finite")
        if not math.isfinite(self.offset) or self.offset < 0.0:
            raise ValueError("offset must be non-negative and finite")
        if not math.isfinite(self.power) or not 0.0 <= self.power <= 1.0:
            raise ValueError("power must lie in [0, 1]")

    @_equation("EQ-OPT-SGD-001")
    def __call__(self, k: int) -> float:
        """Return the step of iteration ``k`` (``k = 1, 2, ...``).

        Args:
            k: Iteration number, at least 1.

        Returns:
            ``scale / (k + offset) ** power``.

        Raises:
            ValueError: If ``k`` is not a positive integer.

        References:
            [EQ-OPT-SGD-001].

        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if self.power == 1.0:
            return self.scale / (k + self.offset)
        return float(self.scale / (k + self.offset) ** self.power)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _vector(values: Sequence[float], name: str) -> list[float]:
    """Return a non-empty finite vector as a list of floats.

    Args:
        values: Candidate entries.
        name: Parameter name for the message.

    Returns:
        The entries as floats.

    Raises:
        ValueError: If the vector is empty or has a non-finite entry.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].
        No mathematical equation is evaluated.

    """
    out = [float(value) for value in values]
    if not out or not all(math.isfinite(value) for value in out):
        raise ValueError(f"{name} must be a non-empty finite vector")
    return out


@_equation("EQ-OPT-SGD-002")
@_scientific_method(
    "uncertis.box_gradient_mapping", operation="numerics.optimize.stationarity_measure"
)
def box_gradient_mapping(
    x: Sequence[float],
    gradient: Sequence[float],
    lower: float | Sequence[float] | None = None,
    upper: float | Sequence[float] | None = None,
    *,
    step: float = 1.0,
) -> tuple[float, ...]:
    """Return the gradient mapping ``G_t(x) = (x - P(x - t g)) / t`` on a box.

    ``G_t(x) = 0`` for some (hence every) ``t > 0`` exactly when ``x`` is
    stationary for ``min f`` on the box: each free coordinate has a zero
    gradient entry, a coordinate at its lower bound has a non-negative entry
    and one at its upper bound a non-positive entry [EQ-OPT-SGD-002].

    Args:
        x: Point of the box.
        gradient: Gradient (or an estimate) at ``x``.
        lower: Lower bound (scalar, per entry or ``None``).
        upper: Upper bound (scalar, per entry or ``None``).
        step: Positive finite ``t``.

    Returns:
        The gradient mapping as a tuple.

    Raises:
        ValueError: For an invalid step, mismatched lengths or a non-finite
            entry.

    Equation:
        [EQ-OPT-SGD-002].

    References:
        [EQ-OPT-SGD-002].

    """
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step must be positive and finite")
    point = _vector(x, "x")
    slope = _vector(gradient, "gradient")
    if len(point) != len(slope):
        raise ValueError("gradient length does not match x")
    target = [a - step * b for a, b in zip(point, slope, strict=True)]
    moved = project_box(target, lower, upper)
    return tuple((a - b) / step for a, b in zip(point, moved, strict=True))


@_equation("EQ-OPT-PROX-002")
def _box_projection(
    lower: float | Sequence[float] | None, upper: float | Sequence[float] | None
) -> Projection:
    """Return the Euclidean projection onto the box ``[lower, upper]``.

    Args:
        lower: Lower bound (scalar, per entry or ``None``).
        upper: Upper bound (scalar, per entry or ``None``).

    Returns:
        Callback applying :func:`~uncertis.numerics.optimize.project_box`.

    References:
        [EQ-OPT-PROX-002]. No further equation is evaluated.

    """

    def project(point: tuple[float, ...]) -> Sequence[float]:
        """Project one point onto the box.

        References:
            [EQ-OPT-PROX-002]. No further equation is evaluated.

        """
        return project_box(point, lower, upper)

    return project


@_equation("EQ-OPT-SGD-001")
def _step_function(step_size: StepSize) -> Callable[[int], float]:
    """Turn a step size or a schedule into a checked function of ``k``.

    Args:
        step_size: Positive constant or callable of the iteration number.

    Returns:
        Function whose value is validated positive and finite at every call.

    Raises:
        ValueError: If a constant step is not positive and finite.

    References:
        [EQ-OPT-SGD-001]. No further equation is evaluated.

    """
    if callable(step_size):
        schedule = step_size

        def scheduled(k: int) -> float:
            """Return the validated scheduled step of iteration ``k``.

            References:
                [EQ-OPT-SGD-001]. No further equation is evaluated.

            """
            value = float(schedule(k))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"step {value!r} at iteration {k} is not positive")
            return value

        return scheduled
    constant = float(step_size)
    if not math.isfinite(constant) or constant <= 0.0:
        raise ValueError("step_size must be positive and finite")

    def fixed(k: int) -> float:
        """Return the constant step.

        References:
            [EQ-OPT-SGD-001]. No further equation is evaluated.

        """
        return constant

    return fixed


@_equation("EQ-OPT-SGD-001")
@_source("REF-POLYAK-JUDITSKY-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.sgd_minimize", operation="numerics.optimize.stochastic_minimize"
)
def sgd_minimize(
    objective: StochasticObjective,
    x0: Sequence[float],
    *,
    iterations: int = 1000,
    step_size: StepSize = 0.01,
    momentum: float = 0.0,
    bounds: tuple[float | Sequence[float] | None, float | Sequence[float] | None]
    | None = None,
    projection: Projection | None = None,
    tail_fraction: float = 0.0,
    on_nonfinite: str = "raise",
    seed: int | RandomStream = 0,
) -> SGDResult:
    """Minimize a stochastic objective by (projected) SGD with averaging.

    At iteration ``k = 1, 2, ...`` the objective is called with the current
    iterate and the child stream ``("sgd", k)`` and returns ``(loss, g_k)``.
    With the step ``alpha_k`` (a constant or ``step_size(k)``) and the
    momentum ``mu`` the update is the heavy-ball form of [EQ-OPT-SGD-001],
    ``v = mu * d - alpha_k g_k`` and ``y = x + v``, followed by the projection
    ``x_new = P(y)``; the velocity kept for the next step is the actual
    displacement ``d = x_new - x``, so a bound removes the part of the motion
    it blocks (a choice of this module). With ``mu = 0`` this is
    ``x_{k+1} = P(x_k - alpha_k g_k)``.

    Args:
        objective: ``(x, stream) -> (loss, gradient)``; the gradient estimate
            must be unbiased for the declared sampling assumptions, which this
            function cannot check.
        x0: Finite start; with ``bounds`` or ``projection`` it must already
            be feasible (the projection must leave it unchanged).
        iterations: Positive number of updates.
        step_size: Positive finite constant, or a callable ``k -> alpha_k``
            such as :class:`PowerDecayStep`.
        momentum: Heavy-ball coefficient in ``[0, 1)``.
        bounds: Optional ``(lower, upper)`` for the box projection of
            :func:`~uncertis.numerics.optimize.project_box`.
        projection: Optional callback returning the Euclidean projection onto
            the feasible set; exclusive with ``bounds``.
        tail_fraction: Fraction in ``[0, 1]`` of the final iterates averaged
            (Polyak-Ruppert); 0 reports the last iterate and 1 averages all
            iterates after their updates.
        on_nonfinite: ``"raise"`` (a ``ValueError``, as Adam does) or
            ``"stop"`` (return a result with ``status="nonfinite"``; the
            iterate before the failing call is kept and the call is counted).
        seed: Integer seed or :class:`RandomStream`.

    Returns:
        :class:`SGDResult` with the loss trace and the counts.

    Raises:
        ValueError: For invalid settings, an infeasible start, a gradient of
            the wrong length, or a non-finite loss or gradient with
            ``on_nonfinite="raise"``.

    Equation:
        [EQ-OPT-SGD-001].

    References:
        [EQ-OPT-SGD-001], [REF-POLYAK-JUDITSKY-1992].

    """
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise ValueError("iterations must be a positive integer")
    if iterations < 1:
        raise ValueError("iterations must be a positive integer")
    alpha = _step_function(step_size)
    if not math.isfinite(momentum) or not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must lie in [0, 1)")
    if not math.isfinite(tail_fraction) or not 0.0 <= tail_fraction <= 1.0:
        raise ValueError("tail_fraction must lie in [0, 1]")
    if on_nonfinite not in ("raise", "stop"):
        raise ValueError("on_nonfinite must be 'raise' or 'stop'")
    if bounds is not None and projection is not None:
        raise ValueError("give bounds or projection, not both")
    x = _vector(x0, "x0")
    dimension = len(x)
    project: Projection | None = (
        projection if bounds is None else _box_projection(*bounds)
    )
    if project is not None:
        start = tuple(float(v) for v in project(tuple(x)))
        if start != tuple(x):
            raise ValueError("x0 must lie in the feasible set")
    stream = seed if isinstance(seed, RandomStream) else RandomStream(seed)
    tail_start = iterations - max(1, int(round(tail_fraction * iterations)))
    averaging = tail_fraction > 0.0
    average = [0.0] * dimension
    averaged_over = 0
    velocity = [0.0] * dimension
    losses: list[float] = []
    completed = 0
    evaluations = 0
    projected_steps = 0
    nonfinite_steps = 0
    status = "max_iterations"
    stop_reason = "iteration budget spent"
    for k in range(1, iterations + 1):
        loss, raw = objective(tuple(x), stream.child("sgd", k))
        evaluations += 1
        gradient = [float(value) for value in raw]
        if len(gradient) != dimension:
            raise ValueError("gradient length does not match the parameters")
        if not math.isfinite(loss) or not all(math.isfinite(g) for g in gradient):
            if on_nonfinite == "raise":
                raise ValueError(f"non-finite loss or gradient at iteration {k}")
            nonfinite_steps = 1
            status = "nonfinite"
            stop_reason = f"non-finite loss or gradient at iteration {k}"
            break
        losses.append(float(loss))
        step = alpha(k)
        trial = [
            xi + momentum * vi - step * gi
            for xi, vi, gi in zip(x, velocity, gradient, strict=True)
        ]
        if project is not None:
            moved = [float(v) for v in project(tuple(trial))]
            if moved != trial:
                projected_steps += 1
            trial = moved
        velocity = [new - old for new, old in zip(trial, x, strict=True)]
        x = trial
        completed += 1
        if averaging and k > tail_start:
            averaged_over += 1
            for index in range(dimension):
                average[index] += (x[index] - average[index]) / averaged_over
    final = tuple(x)
    averaged = tuple(average) if averaging and averaged_over > 0 else None
    return SGDResult(
        x=averaged if averaged is not None else final,
        final_iterate=final,
        averaged_iterate=averaged,
        losses=tuple(losses),
        iterations=completed,
        gradient_evaluations=evaluations,
        averaged_over=averaged_over if averaged is not None else 1,
        projected_steps=projected_steps,
        nonfinite_steps=nonfinite_steps,
        status=status,
        stop_reason=stop_reason,
        converged=False,
    )
