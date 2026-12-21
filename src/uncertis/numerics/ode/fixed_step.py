"""Fixed-step explicit integration of an ordinary differential equation.

A simulator that stops "when the package reaches the ground" or "when the
tank is empty" integrates ``y' = f(t, y)`` until an event function
``g(t, y)`` changes sign. Its quantity of interest is then the state at the
event, and the way the crossing is located inside the last step decides the
order of accuracy that a solution-verification study can observe:

- ``"step"``: report the first grid point with ``g <= 0``. The event time is
  off by up to one step, so the error is ``O(h)`` with a coefficient that
  jumps as the grid slides past the event; every method is capped at order
  one and the convergence history is not smooth.
- ``"linear"``: interpolate ``g`` and the state linearly across the last
  step. The interpolation error is ``O(h^2)``, enough for explicit Euler
  (order 1) and Heun's method (order 2), but it caps the fourth-order
  Runge-Kutta method at order two.
- ``"hermite"``: cubic Hermite interpolation of the state from the values
  and slopes at both ends of the step, with the root of ``g`` on the cubic
  found by the Illinois method. The interpolation error is ``O(h^4)``, so
  the event inherits the order of every method offered here.

The step is fixed on purpose: it is the numerical parameter whose effect a
convergence study measures, so there is no adaptive error control. Explicit
methods are only stable for steps below a limit set by the stiffest
eigenvalue of the Jacobian of ``f`` (``|1 + h lambda| <= 1`` for Euler);
larger steps diverge rather than lose accuracy gracefully. A fixed-step run
has no error or stability control and reports no error estimate: a step above
the stability limit of the method for the problem gives a finite but
meaningless result (explicit Euler on ``y' = -1000 y`` with ``h = 0.01``
returns about ``1e95`` instead of ``0``), so a result should be confirmed by
repeating the run with half the step.

:func:`integrate_to_event` also screens each step for an event function that
dips to zero or below and returns within the step (two crossings closer than
the step), which a test of the grid values alone cannot see; the screen is a
sampling test and is described in that function.

:func:`integrate_fixed_step` uses the same steps over a fixed horizon and
returns the whole grid trajectory. It does nothing but arithmetic on the
state entries, so reverse- or forward-mode automatic differentiation passes
through it; the dynamical test systems of :mod:`uncertis.inverse.filtering` (the
Lorenz-63 and Lorenz-96 models) are built on it.

Guide: docs/foundations/vv-uq-foundations.md

References:
    [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6] (Runge-Kutta
    methods, dense output, and event location),
    [REF-HAIRER-WANNER-1996, Section IV.2] (stability of explicit
    Runge-Kutta methods),
    [REF-DOWELL-JARRATT-1971] (Illinois root finding),
    [REF-GRIEWANK-WALTHER-2008, Chapter 3] (differentiating through the
    fixed-step trajectory).

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.ode._shared import is_real as _is_real

ODE_METHODS = ("euler", "heun", "rk4")
"""Explicit one-step methods of :func:`integrate_to_event` (orders 1, 2, 4)."""

EVENT_LOCATIONS = ("step", "linear", "hermite")
"""Ways of locating the event inside the last step (see the module docstring)."""

METHOD_ORDERS = {"euler": 1, "heun": 2, "rk4": 4}
"""Classical order of accuracy of each method in :data:`ODE_METHODS`."""


class UnresolvedEventError(ValueError):
    """``g`` dips below zero and returns within one step.

    Raised by :func:`rk4_event_sensitivity` when the interpolated minimum of
    ``g`` on a step is clearly negative while ``g`` is positive at both ends,
    and by :func:`integrate_to_event` when the samples of ``g`` on the cubic
    Hermite interpolant of a step show such a dip: two crossings closer than
    the step (the first may well be transversal) or a graze that the step
    cannot resolve. Reducing the step resolves the first case.

    References:
        [EQ-NUM-ODE-006].

    """


Rhs = Callable[[float, Sequence[float]], Sequence[float]]
Event = Callable[[float, Sequence[float]], float]


@dataclass(frozen=True, slots=True)
class EventSolution:
    """State of an ordinary differential equation at a located event.

    Args:
        time: Event time ``t*``.
        state: State ``y(t*)`` from the chosen event location.
        steps: Number of full steps taken (the last one crosses the event).
        evaluations: Number of right-hand-side evaluations, including the
            extra slope a Hermite location needs.
        method: Integration method, one of :data:`ODE_METHODS`.
        location: Event location, one of :data:`EVENT_LOCATIONS`.
        step: Step size ``h``.
        path: ``(t, y)`` at every grid point up to and including the step
            that crosses the event, followed by the located event; empty
            unless the integration was asked to record it.

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002].

    """

    time: float
    state: tuple[float, ...]
    steps: int
    evaluations: int
    method: str
    location: str
    step: float
    path: tuple[tuple[float, tuple[float, ...]], ...] = ()


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _check_state(values: Sequence[float], size: int, what: str) -> list[float]:
    """Return a state as a list of finite floats of the required length.

    Args:
        values: Candidate vector.
        size: Required length.
        what: Name used in the error message.

    Returns:
        The vector as floats.

    Raises:
        ValueError: If the length is wrong or a component is not finite.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
        evaluated.

    """
    vector = [float(value) for value in values]
    if len(vector) != size:
        raise ValueError(f"{what} has length {len(vector)}, expected {size}")
    if not all(map(math.isfinite, vector)):
        raise ValueError(f"{what} is not finite: {vector}")
    return vector


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _slope(rhs: Rhs, t: float, y: Sequence[float], size: int) -> Sequence[float]:
    """Evaluate ``f(t, y)`` and check its length.

    A non-finite slope is caught one step later, when it makes the state
    non-finite, so only the length is checked here.

    Args:
        rhs: Right-hand side.
        t: Time.
        y: State.
        size: Length of the state.

    Returns:
        The slope as returned by ``rhs``.

    Raises:
        ValueError: If the slope does not have the length of the state.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No equation is
        evaluated.

    """
    slope = rhs(t, y)
    if len(slope) != size:
        raise ValueError(f"f(t, y) has length {len(slope)}, expected {size}")
    return slope


@_equation("EQ-NUM-ODE-001")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _advance(
    rhs: Rhs,
    method: str,
    t: float,
    y: list[float],
    slope: Sequence[float],
    h: float,
) -> tuple[list[float], int]:
    """Take one explicit step from ``(t, y)`` whose slope ``f(t, y)`` is known.

    Args:
        rhs: Right-hand side ``f(t, y)``.
        method: One of :data:`ODE_METHODS`.
        t: Current time.
        y: Current state.
        slope: ``f(t, y)``.
        h: Step size.

    Returns:
        The new state and the number of additional ``f`` evaluations.

    References:
        [EQ-NUM-ODE-001], [REF-HAIRER-NORSETT-WANNER-1993, Section II.1].

    """
    size = len(y)
    if method == "euler":
        return [a + h * k for a, k in zip(y, slope, strict=True)], 0
    if method == "heun":
        k2 = _slope(
            rhs, t + h, [a + h * k for a, k in zip(y, slope, strict=True)], size
        )
        half = 0.5 * h
        return [a + half * (k1 + k) for a, k1, k in zip(y, slope, k2, strict=True)], 1
    half = 0.5 * h
    k2 = _slope(
        rhs, t + half, [a + half * k for a, k in zip(y, slope, strict=True)], size
    )
    k3 = _slope(rhs, t + half, [a + half * k for a, k in zip(y, k2, strict=True)], size)
    k4 = _slope(rhs, t + h, [a + h * k for a, k in zip(y, k3, strict=True)], size)
    sixth = h / 6.0
    return [
        a + sixth * (p + 2.0 * q + 2.0 * r + s)
        for a, p, q, r, s in zip(y, slope, k2, k3, k4, strict=True)
    ], 3


@_equation("EQ-NUM-ODE-002")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.6", relation="background")
def _hermite(
    theta: float,
    h: float,
    start: Sequence[float],
    start_slope: Sequence[float],
    end: Sequence[float],
    end_slope: Sequence[float],
) -> list[float]:
    """Evaluate the cubic Hermite interpolant of one step at ``t_n + theta h``.

    Args:
        theta: Fraction of the step, in ``[0, 1]``.
        h: Step size.
        start: ``y_n``.
        start_slope: ``f(t_n, y_n)``.
        end: ``y_{n+1}``.
        end_slope: ``f(t_{n+1}, y_{n+1})``.

    Returns:
        The interpolated state.

    References:
        [EQ-NUM-ODE-002], [REF-HAIRER-NORSETT-WANNER-1993, Section II.6].

    """
    t2 = theta * theta
    t3 = t2 * theta
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + theta
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return [
        h00 * a + h10 * h * da + h01 * b + h11 * h * db
        for a, da, b, db in zip(start, start_slope, end, end_slope, strict=True)
    ]


@_source("REF-DOWELL-JARRATT-1971", where=None, relation="background")
def _illinois(
    function: Callable[[float], float], high_value: float, low_value: float
) -> float:
    """Return the root in ``[0, 1]`` of a function positive at 0 and not at 1.

    Args:
        function: Continuous function of the step fraction.
        high_value: ``function(0) > 0``.
        low_value: ``function(1) <= 0``.

    Returns:
        A fraction ``theta`` with ``function(theta)`` zero to rounding, or the
        midpoint of a bracket narrower than ``1e-15``.

    References:
        [REF-DOWELL-JARRATT-1971]. No registered equation is evaluated.

    """
    if low_value == 0.0:
        return 1.0
    a, fa, b, fb = 0.0, high_value, 1.0, low_value
    side = 0
    for _ in range(200):
        c = (a * fb - b * fa) / (fb - fa)
        fc = function(c)
        if fc == 0.0 or b - a < 1e-15:
            return c
        if fc > 0.0:
            a, fa = c, fc
            if side == -1:
                fb *= 0.5
            side = -1
        else:
            b, fb = c, fc
            if side == 1:
                fa *= 0.5
            side = 1
    return 0.5 * (a + b)


@_equation("EQ-NUM-ODE-002")
@_source("REF-DOWELL-JARRATT-1971", where=None, relation="background")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.6", relation="background")
def _locate_on_cubic(
    event: Event,
    t: float,
    h: float,
    start: tuple[Sequence[float], Sequence[float]],
    end: tuple[Sequence[float], Sequence[float]],
    values: tuple[float, float],
) -> tuple[float, list[float]]:
    """Locate the root of ``g`` on the cubic Hermite interpolant of one step.

    Args:
        event: Event function ``g(t, y)``.
        t: Start of the step.
        h: Step size.
        start: ``(y_n, f(t_n, y_n))``.
        end: ``(y_{n+1}, f(t_{n+1}, y_{n+1}))``.
        values: ``(g_n, g_{n+1})`` with ``g_n > 0 >= g_{n+1}``.

    Returns:
        The event time and the interpolated state there.

    References:
        [EQ-NUM-ODE-002], [REF-HAIRER-NORSETT-WANNER-1993, Section II.6],
        [REF-DOWELL-JARRATT-1971].

    """
    (y, slope), (new, new_slope) = start, end

    def on_cubic(theta: float) -> float:
        """Return ``g`` on the Hermite interpolant at fraction ``theta``.

        References:
            [EQ-NUM-ODE-002].

        """
        return float(event(t + theta * h, _hermite(theta, h, y, slope, new, new_slope)))

    theta = _illinois(on_cubic, *values)
    return t + theta * h, _hermite(theta, h, y, slope, new, new_slope)


@_equation("EQ-NUM-ODE-003")
def _check_advance(t: float, t_new: float, h: float, index: int) -> None:
    """Refuse a step whose floating-point end time equals its start time.

    Args:
        t: Grid time of step ``index - 1``.
        t_new: Grid time ``t_0 + index h`` of step ``index``.
        h: Step size.
        index: Number of the step, from 1.

    Raises:
        ValueError: If ``t_new == t``; the message names ``t`` and the spacing
            of floating-point numbers there.

    References:
        [EQ-NUM-ODE-003]. The grid time is compared, no equation is solved.

    """
    if t_new == t:
        raise ValueError(
            f"step {index} does not advance the time: t_0 + {index} h equals the "
            f"previous grid time t={t!r}, where floating-point numbers are spaced "
            f"{math.ulp(t)!r} apart and the step is {h!r}; integrate in a shifted "
            "time (subtract the time origin) so that the step exceeds the spacing"
        )


@_equation("EQ-NUM-ODE-002")
@_equation("EQ-NUM-ODE-006")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.6", relation="background")
def _screen_step(
    event: Event,
    t: float,
    h: float,
    start: tuple[Sequence[float], Sequence[float]],
    end: tuple[Sequence[float], Sequence[float]],
    values: tuple[float, float],
    samples: int,
) -> None:
    """Refuse a step on which ``g`` dips to zero or below and returns.

    ``g`` is sampled at ``samples`` equally spaced interior points of the step
    on the cubic Hermite interpolant of the state; with the two end values
    this gives ``g_0, ..., g_{m+1}`` at spacing ``1 / (m + 1)`` of the step.
    When ``g_{m+1} > 0`` the step is refused if an interior value is not
    positive or if three consecutive values have a positive second difference
    whose parabola has its vertex strictly inside their span at a negative
    value. When ``g_{m+1} <= 0`` (the step holds the event) the same two rules
    are applied to the values before the first non-positive one, and the step
    is refused if a value after that one is positive again: the crossing that
    would be located is then not the first.

    Args:
        event: Event function ``g(t, y)``.
        t: Start of the step.
        h: Step size.
        start: ``(y_n, f(t_n, y_n))``.
        end: ``(y_{n+1}, f(t_{n+1}, y_{n+1}))``.
        values: ``(g_n, g_{n+1})`` with ``g_n > 0``.
        samples: Number ``m >= 1`` of interior points.

    Raises:
        UnresolvedEventError: If the samples show a dip as described above.
        ValueError: If ``g`` is not finite at an interior point.

    References:
        [EQ-NUM-ODE-002], [EQ-NUM-ODE-006],
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.6].

    """
    (y, slope), (new, new_slope) = start, end
    g, g_new = values
    count = samples + 1
    seen = [g]
    for index in range(1, count):
        theta = index / count
        time = t + theta * h
        value = float(event(time, _hermite(theta, h, y, slope, new, new_slope)))
        if not math.isfinite(value):
            raise ValueError(f"event function is not finite at t={time!r}")
        seen.append(value)
    seen.append(g_new)
    # Values before the first non-positive one (all of them when g_new > 0).
    first = next((k for k, v in enumerate(seen) if v <= 0.0), len(seen))
    low = min(seen)
    reason = ""
    if g_new > 0.0 and first < len(seen):
        reason = f"the interpolated g is {seen[first]!r} <= 0 inside the step"
    elif g_new <= 0.0 and any(v > 0.0 for v in seen[first:]):
        reason = (
            "the interpolated g reaches zero and is positive again before the "
            "end of the step, so the crossing found is not the first"
        )
    else:
        for k in range(0, min(first, len(seen)) - 2):
            a, b, c = seen[k], seen[k + 1], seen[k + 2]
            curvature = c - 2.0 * b + a
            if curvature > 0.0 and abs((c - a) / (2.0 * curvature)) < 1.0:
                vertex = b - (c - a) ** 2 / (8.0 * curvature)
                if vertex < 0.0:
                    low = min(low, vertex)
                    reason = (
                        f"the parabola through three sampled values has a "
                        f"negative minimum {vertex!r}"
                    )
                    break
    if reason:
        raise UnresolvedEventError(
            f"{reason}: on the step [{t!r}, {t + h!r}] the lowest value of g seen "
            f"is {low!r}; two crossings closer than the step or a graze the step "
            "cannot resolve; reduce the step"
        )


@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-002")
@_source("REF-DOWELL-JARRATT-1971", where=None, relation="background")
@_source(
    "REF-HAIRER-NORSETT-WANNER-1993",
    where="Sections II.1 and II.6",
    relation="background",
)
@_scientific_method(
    "uncertis.integrate_to_event", operation="numerics.ode.event_location"
)
def integrate_to_event(
    rhs: Rhs,
    initial_state: Sequence[float],
    event: Event,
    *,
    step: float,
    method: str = "rk4",
    location: str = "hermite",
    start: float = 0.0,
    max_steps: int = 10_000_000,
    record: bool = False,
    event_samples: int = 3,
) -> EventSolution:
    """Integrate ``y' = f(t, y)`` with a fixed step until ``g(t, y)`` reaches zero.

    The explicit method advances ``y_{n+1} = y_n + h Phi(t_n, y_n; h)``
    ([EQ-NUM-ODE-001]) while ``g(t_n, y_n) > 0``. The first step with
    ``g(t_{n+1}, y_{n+1}) <= 0`` contains the event, which is then located
    by ``location`` ([EQ-NUM-ODE-002]): the end of that step, the root of the
    linear interpolant of ``g``, or the root of ``g`` on the cubic Hermite
    interpolant of the state.

    A test of ``g`` at the grid points alone misses an event function that
    dips to zero or below and returns inside one step (two crossings closer
    than the step), and would report a later crossing as the event. Each step
    is therefore screened with ``event_samples`` equally spaced interior
    points: ``g`` is evaluated on the cubic Hermite interpolant of the state
    built from the values and slopes at both ends of the step (the slope at
    the new point is the one the next step needs anyway, so the screen adds
    no right-hand-side evaluation). The step is refused when an interior value
    is not positive, or when the parabola through three consecutive values
    (the two end values count) has a negative minimum strictly inside their
    span. On the step that contains the event the same test is applied up to
    the first non-positive value, and the step is refused if ``g`` is positive
    again after it, but only for ``location="hermite"``, which computes the
    end slope anyway; for ``"step"`` and ``"linear"`` the last step is not
    screened. The screen is a sampling test: it cannot see a dip narrower than
    the sample spacing ``h / (event_samples + 1)``, and nothing is guaranteed
    for such a dip. A fixed-step run has no error or stability control and
    reports no error estimate; a step above the stability limit of the method
    for the problem gives a finite but meaningless result (for example a
    spurious event), so a result should be confirmed by repeating the run
    with half the step. The time of step ``n`` is ``start + n h`` computed in
    floating point and must exceed the time of step ``n - 1``.

    Args:
        rhs: Right-hand side ``f(t, y)`` returning a vector of the length of
            the state.
        initial_state: ``y(start)``.
        event: Event function ``g(t, y)``; must be positive at the start.
        step: Fixed step ``h > 0``.
        method: ``"euler"`` (order 1), ``"heun"`` (order 2), or ``"rk4"``
            (classical fourth-order Runge-Kutta).
        location: ``"step"``, ``"linear"``, or ``"hermite"``.
        start: Initial time.
        max_steps: Largest number of steps before giving up.
        record: Keep the grid points and the event in ``path``.
        event_samples: Number of interior points per step at which ``g`` is
            sampled on the Hermite interpolant (see above); ``0`` switches
            the screen off.

    Returns:
        The event time and state, the work done, and optionally the path.

    Raises:
        ValueError: If the step, method, location, ``max_steps`` or
            ``event_samples`` is invalid, the state, a slope or ``g`` at a
            sample is not finite, the event function is not positive at the
            start, or a step does not advance the floating-point time
            (``start + n h`` equals the previous grid time).
        UnresolvedEventError: If the screen finds that ``g`` dips to zero or
            below and returns inside a step.
        RuntimeError: If no event occurs within ``max_steps`` steps.

    Equation:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002].

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-002],
        [REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6],
        [REF-DOWELL-JARRATT-1971].

    """
    h = float(step)
    if not (math.isfinite(h) and h > 0.0):
        raise ValueError(f"step must be finite and positive, got {step!r}")
    if method not in ODE_METHODS:
        raise ValueError(f"method must be one of {ODE_METHODS}, got {method!r}")
    if location not in EVENT_LOCATIONS:
        raise ValueError(f"location must be one of {EVENT_LOCATIONS}, got {location!r}")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")
    if (
        isinstance(event_samples, bool)
        or not isinstance(event_samples, int)
        or event_samples < 0
    ):
        raise ValueError(
            f"event_samples must be a non-negative integer, got {event_samples!r}"
        )
    t = float(start)
    if not math.isfinite(t):
        raise ValueError(f"start must be finite, got {start!r}")
    y = _check_state(initial_state, len(initial_state), "initial_state")
    size = len(y)
    if size == 0:
        raise ValueError("initial_state must not be empty")
    g = float(event(t, y))
    if not (math.isfinite(g) and g > 0.0):
        raise ValueError(f"event function must be positive at the start, got {g!r}")
    slope = _slope(rhs, t, y, size)
    evaluations = 1
    path: list[tuple[float, tuple[float, ...]]] = [(t, tuple(y))] if record else []
    for steps in range(1, max_steps + 1):
        t_new = start + steps * h
        _check_advance(t, t_new, h, steps)
        new, extra = _advance(rhs, method, t, y, slope, h)
        evaluations += extra
        if not all(map(math.isfinite, new)):
            raise ValueError(f"state is not finite after step {steps}: {new}")
        g_new = float(event(t_new, new))
        if not math.isfinite(g_new):
            raise ValueError(f"event function is not finite at t={t_new!r}")
        if record:
            path.append((t_new, tuple(new)))
        if g_new <= 0.0:
            if location == "step":
                time, state = t_new, new
            elif location == "linear":
                theta = g / (g - g_new)
                time = t + theta * h
                state = [a + theta * (b - a) for a, b in zip(y, new, strict=True)]
            else:
                new_slope = _slope(rhs, t_new, new, size)
                evaluations += 1
                if event_samples:
                    _screen_step(
                        event,
                        t,
                        h,
                        (y, slope),
                        (new, new_slope),
                        (g, g_new),
                        event_samples,
                    )
                time, state = _locate_on_cubic(
                    event, t, h, (y, slope), (new, new_slope), (g, g_new)
                )
            if record:
                path.append((time, tuple(state)))
            return EventSolution(
                time,
                tuple(state),
                steps,
                evaluations,
                method,
                location,
                h,
                tuple(path),
            )
        new_slope = _slope(rhs, t_new, new, size)
        evaluations += 1
        if event_samples:
            _screen_step(
                event,
                t,
                h,
                (y, slope),
                (new, new_slope),
                (g, g_new),
                event_samples,
            )
        t, y, g, slope = t_new, new, g_new, new_slope
    raise RuntimeError(f"no event within {max_steps} steps of size {h!r}")


@dataclass(frozen=True, slots=True)
class FixedStepTrajectory:
    """Grid solution of an ordinary differential equation over a fixed horizon.

    Args:
        times: Grid times ``t_n = t_0 + n h`` for ``n = 0..steps``.
        states: States ``y_n`` at the grid times; ``states[0]`` is ``y_0``.
        method: Integration method, one of :data:`ODE_METHODS`.
        step: Step size ``h``.
        evaluations: Number of right-hand-side evaluations.

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-003].

    """

    times: tuple[float, ...]
    states: tuple[tuple[float, ...], ...]
    method: str
    step: float
    evaluations: int

    @property
    @_equation("EQ-NUM-ODE-003")
    def final_state(self) -> tuple[float, ...]:
        """Return ``y_N``, the state at the end of the horizon.

        References:
            [EQ-NUM-ODE-003].

        """
        return self.states[-1]


@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-003")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Sections 3.1-3.2, Table 3.4 and Eq. (3.12)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives propagation of tangents and adjoints through a differentiable "
        "program, including compatible integration steps. The time-stepping "
        "schemes are separate."
    ),
)
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
@_scientific_method(
    "uncertis.integrate_fixed_step", operation="numerics.ode.fixed_step_trajectory"
)
def integrate_fixed_step(
    rhs: Rhs,
    t0: float,
    y0: Sequence[float],
    *,
    step: float,
    steps: int,
    method: str = "rk4",
) -> FixedStepTrajectory:
    """Integrate ``y' = f(t, y)`` over ``steps`` fixed steps and keep every state.

    The explicit method of [EQ-NUM-ODE-001] advances
    ``y_{n+1} = y_n + h Phi(t_n, y_n; h)`` on the grid ``t_n = t_0 + n h``
    ([EQ-NUM-ODE-003]). The update is plain arithmetic on the state entries,
    so the entries may be automatic-differentiation variables
    (:class:`~uncertis.numerics.ReverseVariable` inside
    :func:`~uncertis.numerics.reverse_gradient`, or forward-mode duals): the
    trajectory, and any functional of it, is then differentiated exactly
    through every stage of every step. Only entries that are plain real
    numbers are checked for finiteness; the right-hand side must also be
    written with arithmetic operators (or ``admath``) for this to work.

    The run has no error or stability control and reports no error estimate:
    a step above the stability limit of the method for the problem gives a
    finite but meaningless result (explicit Euler on ``y' = -1000 y`` with
    ``h = 0.01`` returns about ``1e95``), so a result should be confirmed by
    repeating the run with half the step.

    Args:
        rhs: Right-hand side ``f(t, y)`` returning a vector of the length of
            the state.
        t0: Initial time.
        y0: Initial state ``y(t0)``.
        step: Fixed step ``h > 0``.
        steps: Number of steps ``N >= 0``; the horizon is ``t0 + N h``.
        method: ``"euler"``, ``"heun"``, or ``"rk4"``.

    Returns:
        Grid times, the ``N + 1`` states, and the work done.

    Raises:
        ValueError: If the step, the number of steps, or the method is
            invalid, the state is empty, a slope has the wrong length, a
            real-valued state becomes non-finite, or a step does not advance
            the floating-point time (``t0 + n h`` equals the previous grid
            time).

    Equation:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-003].

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-003],
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """
    h = float(step)
    if not (math.isfinite(h) and h > 0.0):
        raise ValueError(f"step must be finite and positive, got {step!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
    if method not in ODE_METHODS:
        raise ValueError(f"method must be one of {ODE_METHODS}, got {method!r}")
    start = float(t0)
    if not math.isfinite(start):
        raise ValueError(f"t0 must be finite, got {t0!r}")
    y = list(y0)
    size = len(y)
    if size == 0:
        raise ValueError("y0 must not be empty")
    if not all(math.isfinite(value) for value in y if _is_real(value)):
        raise ValueError(f"y0 is not finite: {y}")
    times = [start]
    states = [tuple(y)]
    evaluations = 0
    t = start
    for index in range(1, steps + 1):
        t_new = start + index * h
        _check_advance(t, t_new, h, index)
        slope = _slope(rhs, t, y, size)
        y, extra = _advance(rhs, method, t, y, slope, h)
        evaluations += 1 + extra
        if not all(math.isfinite(value) for value in y if _is_real(value)):
            raise ValueError(f"state is not finite after step {index}: {y}")
        t = t_new
        times.append(t)
        states.append(tuple(y))
    return FixedStepTrajectory(tuple(times), tuple(states), method, h, evaluations)
