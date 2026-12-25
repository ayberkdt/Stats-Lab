"""Finite-difference gradients, Jacobians, and Hessians.

Steps scale with the magnitude of each coordinate and are rounded so that
``x_i + h_i`` is exactly representable; when the function fails on one side
of a coordinate, a one-sided formula is used instead. Every routine reports
how many function evaluations it spent. :func:`checked_central_jacobian`
repeats the central difference over a sequence of halved steps and returns
an error estimate and a status for every entry.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, known_number
from uncertis.core._checks import finite_value as _finite_value
from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import Matrix, Vector, as_vector, transpose
from uncertis.numerics.optimize._common import _EPS, ScalarFunction, VectorFunction

_FORWARD_FACTOR = math.sqrt(_EPS)
_CENTRAL_FACTOR = _EPS ** (1.0 / 3.0)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _per_coordinate(
    value: float | Sequence[float] | None, size: int, name: str, default: float
) -> Vector:
    """Broadcast an optional positive scalar or sequence to one value per axis.

    Args:
        value: ``None`` (use ``default``), a positive scalar, or a sequence of
            positive values of length ``size``.
        size: Number of coordinates.
        name: Parameter name for error messages.
        default: Value used when ``value`` is ``None``.

    Returns:
        Tuple of ``size`` positive finite values.

    Raises:
        TypeError: If a value is not real.
        ValueError: If a value is not positive and finite or the length differs.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    if value is None:
        return (default,) * size
    if isinstance(value, Sequence) and not isinstance(value, str):
        values = tuple(require_finite_real(v, name=name) for v in value)
        if len(values) != size:
            raise ValueError(f"{name} must have one entry per coordinate")
    else:
        values = (require_finite_real(value, name=name),) * size
    if any(v <= 0.0 for v in values):
        raise ValueError(f"{name} must be positive")
    return values


@_equation("EQ-OPT-FD-003")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 5.4", relation="background")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _difference_steps(
    point: Vector,
    *,
    factor: float,
    relative_step: float | None,
    step: float | Sequence[float] | None,
    typical_scale: float | Sequence[float] | None,
) -> Vector:
    """Return per-coordinate finite-difference steps.

    With an explicit ``step`` the steps are used as given (absolute). Otherwise
    ``h_i = c max(|x_i|, typ_i)`` with ``c = relative_step`` when supplied
    (the pre-0.16 rule ``c max(1, |x_i|)`` is the special case ``typ_i = 1``)
    and ``c = factor`` (``sqrt(eps)`` forward, ``eps^(1/3)`` central) by
    default. The step is then rounded so that ``x_i + h_i`` is exactly
    representable, which removes one rounding error from the quotient.

    Args:
        point: Evaluation point.
        factor: Default relative factor for the difference formula.
        relative_step: Optional legacy relative factor ``c``.
        step: Optional absolute step (scalar or per coordinate).
        typical_scale: Typical magnitude of each coordinate (default 1).

    Returns:
        Positive steps, one per coordinate.

    Raises:
        ValueError: If a step or scale is not positive and finite.

    Equation:
        [EQ-OPT-FD-003].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1],
        [REF-DENNIS-SCHNABEL-1996, Section 5.4].

    """
    size = len(point)
    if step is not None:
        raw = _per_coordinate(step, size, "step", 1.0)
    else:
        if relative_step is None:
            multiplier = factor
        else:
            multiplier = require_finite_real(relative_step, name="relative_step")
            if multiplier <= 0.0:
                raise ValueError("relative_step must be positive")
        scales = _per_coordinate(typical_scale, size, "typical_scale", 1.0)
        raw = tuple(
            multiplier * max(abs(x), s) for x, s in zip(point, scales, strict=True)
        )
    steps: list[float] = []
    for x, h in zip(point, raw, strict=True):
        exact = (x + h) - x
        steps.append(exact if exact > 0.0 else h)
    return tuple(steps)


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _try_value(function: ScalarFunction, point: Vector) -> float | None:
    """Evaluate a scalar function, returning ``None`` on failure.

    A ``ValueError`` or ``ArithmeticError`` from the function, or a non-finite
    result, counts as a failure (for example a point outside the domain).

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

    """
    try:
        value = function(point)
    except (ValueError, ArithmeticError):
        return None
    if isinstance(value, bool):
        raise TypeError("objective must return a real number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError("objective must return a real number") from error
    return result if math.isfinite(result) else None


@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _try_vector(function: VectorFunction, point: Vector) -> Vector | None:
    """Evaluate a vector function, returning ``None`` on failure.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

    """
    try:
        raw = function(point)
    except (ValueError, ArithmeticError):
        return None
    values = tuple(float(v) for v in raw)
    return values if all(math.isfinite(v) for v in values) else None


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _moved(point: Vector, index: int, delta: float) -> Vector:
    """Return ``point`` with coordinate ``index`` shifted by ``delta``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    moved = list(point)
    moved[index] += delta
    return tuple(moved)


@_equation("EQ-OPT-FD-004")
@_source("REF-FORNBERG-1988", where=None, relation="background")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _one_sided(
    evaluate: Callable[[Vector], Vector | None],
    point: Vector,
    centre: Vector,
    index: int,
    h: float,
    near: Vector,
    direction: float,
) -> tuple[Vector, int]:
    """Return a one-sided derivative estimate along one axis.

    Uses the second-order formula ``(-3 f0 + 4 f1 - f2) / (2 h)`` (with the
    sign of ``direction``) when ``f(x + 2 s h)`` is finite and the first-order
    quotient ``(f1 - f0) / (s h)`` otherwise.

    Args:
        evaluate: Function returning the (vector) value or ``None``.
        point: Evaluation point.
        centre: Function value at ``point``.
        index: Coordinate index.
        h: Positive step.
        near: Value at ``point + s h e_i``.
        direction: ``+1`` for forward and ``-1`` for backward differences.

    Returns:
        Derivative estimate per output component and evaluations used.

    Equation:
        [EQ-OPT-FD-004].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1],
        [REF-FORNBERG-1988].

    """
    far = evaluate(_moved(point, index, 2.0 * direction * h))
    if far is not None and len(far) == len(centre):
        return (
            tuple(
                direction * (-3.0 * c + 4.0 * n - f) / (2.0 * h)
                for c, n, f in zip(centre, near, far, strict=True)
            ),
            1,
        )
    return (
        tuple(direction * (n - c) / h for c, n in zip(centre, near, strict=True)),
        1,
    )


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-004")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _difference_columns(
    evaluate: Callable[[Vector], Vector | None],
    point: Vector,
    steps: Vector,
    *,
    central: bool,
    centre: Vector | None,
) -> tuple[list[Vector], int]:
    """Return derivative columns along every axis with one-sided fallback.

    Args:
        evaluate: Function returning the (vector) value or ``None`` on failure.
        point: Evaluation point.
        steps: Positive step per coordinate.
        central: Use central differences when both sides are finite.
        centre: Known value at ``point`` or ``None``.

    Returns:
        One derivative vector per coordinate and the evaluation count.

    Raises:
        ValueError: If the function fails on both sides of a coordinate or at
            ``point`` when a one-sided formula needs it.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-004].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    evaluations = 0
    columns: list[Vector] = []
    base = centre

    def at_centre() -> Vector:
        """Return (and cache) the value at the evaluation point.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

        """
        nonlocal base, evaluations
        if base is None:
            evaluations += 1
            base = evaluate(point)
            if base is None:
                raise ValueError("function is not finite at the evaluation point")
        return base

    for index, h in enumerate(steps):
        upper = evaluate(_moved(point, index, h))
        evaluations += 1
        if central:
            lower = evaluate(_moved(point, index, -h))
            evaluations += 1
            if upper is not None and lower is not None:
                if len(upper) != len(lower):
                    raise ValueError("vector function changed output length")
                columns.append(
                    tuple(
                        (u - v) / (2.0 * h) for u, v in zip(upper, lower, strict=True)
                    )
                )
                continue
        else:
            lower = None
            if upper is not None:
                value = at_centre()
                if len(upper) != len(value):
                    raise ValueError("vector function changed output length")
                columns.append(
                    tuple((u - c) / h for u, c in zip(upper, value, strict=True))
                )
                continue
            lower = evaluate(_moved(point, index, -h))
            evaluations += 1
        if upper is None and lower is None:
            raise ValueError(
                f"function is not finite on either side of coordinate {index}; "
                "supply a smaller step"
            )
        value = at_centre()
        if upper is not None:
            column, used = _one_sided(evaluate, point, value, index, h, upper, 1.0)
        else:
            assert lower is not None
            column, used = _one_sided(evaluate, point, value, index, h, lower, -1.0)
        evaluations += used
        columns.append(column)
    return columns, evaluations


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-003")
@_equation("EQ-OPT-FD-004")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 5.4", relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1, Eqs. (8.7)-(8.8), pp. 196-197",
    review="equation_read",
    relation="background",
    note=(
        "Gives the centered gradient stencil and its truncation order. "
        "One-sided handling of unavailable points is local."
    ),
)
@_scientific_method(
    "uncertis.central_gradient", operation="numerics.derivative.finite_difference"
)
def central_gradient(
    function: ScalarFunction,
    x: Sequence[float],
    *,
    relative_step: float | None = None,
    step: float | Sequence[float] | None = None,
    typical_scale: float | Sequence[float] | None = None,
) -> tuple[Vector, int]:
    """Approximate a gradient by central differences with one-sided fallback.

    The default step is ``h_i = eps^(1/3) max(|x_i|, typ_i)``, which balances
    the ``O(h^2)`` truncation and ``O(eps/h)`` rounding errors of the central
    quotient. When the function raises ``ValueError`` (or an arithmetic
    error) or returns a non-finite value on one side, the second-order
    one-sided formula on the other side is used (first-order if ``x + 2h``
    also fails), so gradients next to a domain boundary remain available.

    Args:
        function: Scalar function of a vector.
        x: Finite evaluation point.
        relative_step: Optional relative factor ``c`` in ``h_i = c max(|x_i|,
            typ_i)``; ``None`` uses ``eps^(1/3)``. Passing ``1e-6`` with the
            default typical scale reproduces the rule of releases before 0.16.
        step: Optional absolute step (scalar or one per coordinate);
            overrides the relative rule.
        typical_scale: Typical magnitude ``typ_i`` of each coordinate
            (default ``1``). Supply it for parameters on scales far from one,
            for example ``1e-6``, so the step is not much larger than the
            parameter itself.

    Returns:
        Gradient approximation and the number of function evaluations.

    Raises:
        ValueError: If the function fails on both sides of a coordinate.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-003], [EQ-OPT-FD-004].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1],
        [REF-DENNIS-SCHNABEL-1996, Section 5.4].

    """
    if relative_step is not None:
        known_number(relative_step, "relative_step")
    if typical_scale is not None:
        finite_entries((typical_scale,), "typical_scale")
    point = as_vector(x, name="x")
    steps = _difference_steps(
        point,
        factor=_CENTRAL_FACTOR,
        relative_step=relative_step,
        step=step,
        typical_scale=typical_scale,
    )

    def evaluate(at: Vector) -> Vector | None:
        """Wrap the scalar function as a one-component vector function.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

        """
        value = _try_value(function, at)
        return None if value is None else (value,)

    columns, evaluations = _difference_columns(
        evaluate, point, steps, central=True, centre=None
    )
    return tuple(column[0] for column in columns), evaluations


@_equation("EQ-OPT-FD-003")
@_equation("EQ-OPT-FD-004")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 5.4", relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1, Eqs. (8.1)-(8.6)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the forward coordinate stencil and step-size error tradeoff. "
        "Backward fallback is local."
    ),
)
@_scientific_method(
    "uncertis.forward_gradient", operation="numerics.derivative.finite_difference"
)
def forward_gradient(
    function: ScalarFunction,
    x: Sequence[float],
    *,
    value: float | None = None,
    step: float | Sequence[float] | None = None,
    typical_scale: float | Sequence[float] | None = None,
) -> tuple[Vector, int]:
    """Approximate a gradient by forward differences with backward fallback.

    The default step is ``h_i = sqrt(eps) max(|x_i|, typ_i)``; the error is
    ``O(h) + O(eps/h)``, about ``1e-8`` relative, at roughly half the cost of
    central differences. A failing forward evaluation falls back to the
    one-sided backward formula.

    Args:
        function: Scalar function of a vector.
        x: Finite evaluation point.
        value: Optional known value ``f(x)``, saving one evaluation.
        step: Optional absolute step (scalar or one per coordinate).
        typical_scale: Typical magnitude of each coordinate (default ``1``).

    Returns:
        Gradient approximation and the number of function evaluations.

    Raises:
        ValueError: If the function fails at ``x`` or on both sides.

    Equation:
        [EQ-OPT-FD-003], [EQ-OPT-FD-004].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1],
        [REF-DENNIS-SCHNABEL-1996, Section 5.4].

    """
    if typical_scale is not None:
        finite_entries((typical_scale,), "typical_scale")
    point = as_vector(x, name="x")
    steps = _difference_steps(
        point,
        factor=_FORWARD_FACTOR,
        relative_step=None,
        step=step,
        typical_scale=typical_scale,
    )

    def evaluate(at: Vector) -> Vector | None:
        """Wrap the scalar function as a one-component vector function.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

        """
        result = _try_value(function, at)
        return None if result is None else (result,)

    centre = None if value is None else (require_finite_real(value, name="value"),)
    columns, evaluations = _difference_columns(
        evaluate, point, steps, central=False, centre=centre
    )
    return tuple(column[0] for column in columns), evaluations


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-003")
@_equation("EQ-OPT-FD-004")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1, Eqs. (8.7), (8.10)-(8.12), pp. 197-198",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the centered scalar formula and componentwise directional "
        "Jacobian approximation, combined for the vector stencil."
    ),
)
@_scientific_method(
    "uncertis.central_jacobian", operation="numerics.derivative.finite_difference"
)
def central_jacobian(
    function: VectorFunction,
    x: Sequence[float],
    *,
    relative_step: float | None = None,
    step: float | Sequence[float] | None = None,
    typical_scale: float | Sequence[float] | None = None,
) -> tuple[Matrix, int]:
    """Approximate the Jacobian of a vector function by central differences.

    Steps and the one-sided fallback follow :func:`central_gradient`: the step
    is ``eps^(1/3) max(|x_i|, typ_i)`` with ``typ_i = 1`` by default (the
    Dennis-Schnabel rule; SciPy uses the same ``max(1, |x_i|)`` floor). A
    coordinate much smaller than one, such as a ``1e-7`` coefficient of a
    rational model, therefore gets an absolute step near ``6e-6``, many times
    its own size, and the difference can be wrong in every digit. Pass
    ``typical_scale`` (the expected size of each coordinate) for such
    coordinates; :func:`least_squares` forwards its own ``typical_scale``.

    Args:
        function: Vector-valued function of a vector.
        x: Finite evaluation point.
        relative_step: Optional relative factor; ``None`` uses ``eps^(1/3)``.
        step: Optional absolute step (scalar or one per coordinate).
        typical_scale: Typical magnitude of each coordinate (default ``1``).

    Returns:
        ``m`` by ``n`` Jacobian approximation and evaluation count.

    Raises:
        ValueError: If the function fails on both sides of a coordinate or
            changes its output length.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-003], [EQ-OPT-FD-004].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    point = as_vector(x, name="x")
    steps = _difference_steps(
        point,
        factor=_CENTRAL_FACTOR,
        relative_step=relative_step,
        step=step,
        typical_scale=typical_scale,
    )

    def evaluate(at: Vector) -> Vector | None:
        """Evaluate the vector function, ``None`` on failure.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

        """
        return _try_vector(function, at)

    columns, evaluations = _difference_columns(
        evaluate, point, steps, central=True, centre=None
    )
    return transpose(tuple(columns)), evaluations


JACOBIAN_CHECK_STATUSES = ("plateau", "no_plateau", "nonsmooth")

# A probe step that is not a power of two times any step of the halving
# sequence, so an aliased plateau of that sequence shows up in it.
_PROBE_FACTOR = 0.37
# Rounding noise of a difference quotient doubles when the step halves; a
# change of successive differences beyond this factor is not noise.
_BREAK_FACTOR = 8.0
_MAX_PROBES = 3
_MAX_DOMAIN_FAILURES = 8

# One central difference of a coordinate: step, quotient per output, modelled
# rounding noise per output, scaled second difference per output.
_Level = tuple[float, Vector, Vector, Vector]


@dataclass(frozen=True, slots=True)
class CheckedJacobian:
    """A central-difference Jacobian with a per-entry error estimate.

    Args:
        jacobian: ``m`` by ``n`` matrix of extrapolated central differences.
        error_estimate: Estimated absolute error of each entry: one third of
            the last change of the difference quotient plus the modelled
            rounding noise, raised to the disagreement with every finer step
            and with the off-lattice probe. It is an estimate from the
            observed sequence, not a bound.
        status: One of :data:`JACOBIAN_CHECK_STATUSES` per entry.
            ``"plateau"``: successive quotients contracted at the rate of a
            smooth function (or sat on the rounding floor) and the probe
            agreed. ``"nonsmooth"``: the scaled second difference did not
            shrink with the step, as at a kink, a jump or a pole inside the
            step. ``"no_plateau"``: neither; the entry carries no evidence.
        steps: Step of the level each entry was taken from.
        evaluations: Number of function evaluations spent.

    References:
        [EQ-OPT-FD-005], [REF-RIDDERS-1982].

    """

    jacobian: Matrix
    error_estimate: Matrix
    status: tuple[tuple[str, ...], ...]
    steps: Matrix
    evaluations: int

    @property
    @_equation("EQ-OPT-FD-005")
    def verified(self) -> bool:
        """Return whether every entry reached the ``"plateau"`` status.

        References:
            [EQ-OPT-FD-005].

        """
        return all(state == "plateau" for row in self.status for state in row)


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-005")
@_source("REF-HIGHAM-2002", where="Chapter 1", relation="background")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 8.1", relation="background")
def _difference_level(
    function: VectorFunction, point: Vector, centre: Vector, index: int, h: float
) -> tuple[int, _Level | None]:
    """Form one central difference of coordinate ``index`` with step ``h``.

    The rounding noise of the quotient is modelled for a backward-stable
    function: ``eps |f|`` from the last operation and ``eps |x_j| |df/dx_j|``
    from the rounding of the argument inside the function, on both sides.

    Args:
        function: Vector-valued function.
        point: Evaluation point.
        centre: Function value at ``point``.
        index: Coordinate that is moved.
        h: Positive step.

    Returns:
        Evaluations spent and the level, or ``None`` for the level when the
        function failed on a side. Zero evaluations with ``None`` mean that
        the step no longer changes the coordinate.

    Raises:
        ValueError: If the function changes its output length.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-005].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1], [REF-HIGHAM-2002, Chapter 1].

    """
    plus = _moved(point, index, h)
    minus = _moved(point, index, -h)
    if plus[index] == point[index] or minus[index] == point[index]:
        return 0, None
    upper = _try_vector(function, plus)
    if upper is None:
        return 1, None
    lower = _try_vector(function, minus)
    if lower is None:
        return 2, None
    if len(upper) != len(centre) or len(lower) != len(centre):
        raise ValueError("function changed its output length")
    actual = plus[index] - minus[index]
    quotient = tuple((a - b) / actual for a, b in zip(upper, lower, strict=True))
    rounding = tuple(
        2.0 * _EPS * (max(abs(a), abs(b), abs(c)) + abs(point[index]) * abs(q)) / actual
        for a, b, c, q in zip(upper, lower, centre, quotient, strict=True)
    )
    curvature = tuple(
        abs((a - c) - (c - b)) / (0.5 * actual)
        for a, b, c in zip(upper, lower, centre, strict=True)
    )
    return 2, (0.5 * actual, quotient, rounding, curvature)


@_equation("EQ-OPT-FD-005")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 5.4", relation="background")
@_source("REF-RIDDERS-1982", where=None, relation="background")
def _sequence_settled(levels: Sequence[_Level], start: int, output: int) -> bool:
    """Decide whether halving the step further can still help one output.

    The sequence is settled when the last two changes of the quotient are
    below the rounding noise, or when the changes contracted twice in a row
    and have since grown twice at the rate of rounding noise (the step has
    passed its optimum).

    Args:
        levels: Levels of one coordinate, coarsest first.
        start: First level after the last break of the sequence.
        output: Output component.

    Returns:
        Whether the sequence is settled for this output.

    Equation:
        [EQ-OPT-FD-005].

    References:
        [REF-RIDDERS-1982], [REF-DENNIS-SCHNABEL-1996, Section 5.4].

    """
    last = len(levels) - 1
    changes = [
        abs(levels[k][1][output] - levels[k - 1][1][output])
        for k in range(start + 1, last + 1)
    ]
    if len(changes) < 2:
        return False
    if (
        changes[-1] / 3.0 <= levels[last][2][output]
        and changes[-2] / 3.0 <= levels[last - 1][2][output]
    ):
        return True
    if len(changes) < 5:
        return False
    grew = (
        changes[-3] < changes[-2] <= _BREAK_FACTOR * changes[-3]
        and changes[-2] < changes[-1] <= _BREAK_FACTOR * changes[-2]
    )
    if not grew:
        return False
    return any(
        changes[q] <= 0.5 * changes[q - 1] <= 0.25 * changes[q - 2]
        for q in range(2, len(changes) - 2)
    )


@_equation("EQ-OPT-FD-005")
@_source("REF-RIDDERS-1982", where=None, relation="background")
def _select_level(
    levels: Sequence[_Level], start: int, output: int
) -> tuple[int, float, float, str]:
    """Choose the level whose extrapolated value has the smallest estimate.

    For level ``k`` the value is ``D_k + (D_k - D_(k-1)) / 3`` and its
    estimate ``|D_k - D_(k-1)| / 3 + r_k``, raised to the disagreement with
    every finer quotient beyond three times that quotient's own noise. Levels
    before ``start`` are not candidates.

    Args:
        levels: Levels of one coordinate, coarsest first (at least two).
        start: First level after the last break of the sequence.
        output: Output component.

    Returns:
        Level index, value, error estimate and status.

    Equation:
        [EQ-OPT-FD-005].

    References:
        [REF-RIDDERS-1982].

    """
    last = len(levels) - 1
    quotients = [level[1][output] for level in levels]
    noise = [level[2][output] for level in levels]
    changes = [0.0] + [abs(quotients[k] - quotients[k - 1]) for k in range(1, last + 1)]
    if start >= last:
        return last, quotients[last], max(changes[last], noise[last]), "no_plateau"
    best = start + 1
    best_value = quotients[best]
    best_error = math.inf
    for k in range(start + 1, last + 1):
        value = quotients[k] + (quotients[k] - quotients[k - 1]) / 3.0
        error = changes[k] / 3.0 + noise[k]
        for finer in range(k + 1, last + 1):
            error = max(error, abs(value - quotients[finer]) - 3.0 * noise[finer])
        if error <= best_error:
            best, best_value, best_error = k, value, error
    at_floor = changes[best] / 3.0 <= noise[best]
    bend = levels[best][3][output]
    smooth = bend <= 0.75 * levels[best - 1][3][output] or bend <= 4.0 * noise[best]
    ordered = False
    if best >= start + 2:
        now = quotients[best] - quotients[best - 1]
        before = quotients[best - 1] - quotients[best - 2]
        # The truncation term h^2 f'''/6 divides by four per halving.
        ordered = now != 0.0 and 2.0 <= before / now <= _BREAK_FACTOR
    if (at_floor or ordered) and smooth:
        return best, best_value, best_error, "plateau"
    if not smooth and bend > 8.0 * best_error:
        return best, best_value, max(best_error, 0.5 * bend), "nonsmooth"
    spread = max(changes[max(start + 1, best - 1) : best + 2])
    return best, best_value, max(best_error, spread), "no_plateau"


@_equation("EQ-OPT-FD-001")
@_equation("EQ-OPT-FD-003")
@_equation("EQ-OPT-FD-005")
@_source("REF-DENNIS-SCHNABEL-1996", where="Section 5.4", relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1, pp. 196-198",
    review="locator_checked",
    relation="background",
    note=(
        "Discusses truncation and roundoff for finite-difference derivatives. "
        "The specific multiple-step error estimator is local."
    ),
)
@_source("REF-RIDDERS-1982", where=None, relation="background")
@_scientific_method(
    "uncertis.checked_central_jacobian",
    operation="numerics.derivative.checked_finite_difference",
)
def checked_central_jacobian(
    function: VectorFunction,
    x: Sequence[float],
    *,
    typical_scale: float | Sequence[float] | None = None,
    max_levels: int = 24,
) -> CheckedJacobian:
    """Approximate a Jacobian by central differences and estimate its error.

    For each coordinate the step starts at ``eps^(1/3) max(|x_j|, typ_j)``
    and is halved. Each level gives a central quotient ``D_k``; the value
    reported is the Richardson extrapolate ``D_k + (D_k - D_(k-1)) / 3`` of
    the level with the smallest error estimate
    ``|D_k - D_(k-1)| / 3 + r_k``, where
    ``r_k = 2 eps (max |f| + |x_j| |D_k|) / (2 h_k)`` models the rounding
    noise of a backward-stable function. Halving stops when two successive
    changes are below the noise, when the changes have turned from
    contracting to growing, or at ``max_levels``.

    Three checks guard the estimate. A change that jumps by more than noise
    can (a factor of eight) breaks the sequence, and the levels before the
    break are discarded: they sampled something else, as coarse steps do
    across a kink or when the function oscillates inside the step. The
    chosen value must agree with every finer quotient. And one further
    quotient at ``0.37`` times the last step, which is not a power of two
    times the others, must agree as well; if it does not, halving continues.

    The status of an entry says what was observed, not what is true of the
    function. In particular a feature narrower than every step that was
    tried cannot be seen by any difference formula: the default starting
    step assumes that the function varies on the scale ``max(|x_j|, 1)``, so
    pass ``typical_scale`` when a coordinate varies on a much smaller scale.
    The cost is eight evaluations per coordinate at least (three levels and
    one probe) and ``2 max_levels + 6`` at most, plus restarts next to a
    domain boundary, against two for :func:`central_jacobian`, whose
    defaults are unchanged.

    Args:
        function: Vector-valued function of a vector. A ``ValueError`` or
            ``ArithmeticError`` it raises, or a non-finite value, counts as a
            point outside its domain; the step then restarts below
            ``eps^(1/3) |x_j|``.
        x: Finite evaluation point.
        typical_scale: Typical magnitude of each coordinate (default ``1``).
        max_levels: Largest number of halving levels per coordinate, from 3
            to 30.

    Returns:
        The Jacobian with error estimates, statuses, steps and the
        evaluation count.

    Raises:
        TypeError: If ``max_levels`` is not an integer.
        ValueError: If ``max_levels`` is out of range, the function is not
            finite at ``x``, changes its output length, or has no two usable
            steps for a coordinate.

    Equation:
        [EQ-OPT-FD-001], [EQ-OPT-FD-003], [EQ-OPT-FD-005].

    References:
        [REF-RIDDERS-1982], [REF-NOCEDAL-WRIGHT-2006, Section 8.1],
        [REF-DENNIS-SCHNABEL-1996, Section 5.4].

    """
    if isinstance(max_levels, bool) or not isinstance(max_levels, int):
        raise TypeError("max_levels must be an integer")
    if not 3 <= max_levels <= 30:
        raise ValueError("max_levels must be between 3 and 30")
    point = as_vector(x, name="x")
    size = len(point)
    scales = _per_coordinate(typical_scale, size, "typical_scale", 1.0)
    centre = _try_vector(function, point)
    if centre is None:
        raise ValueError("function is not finite at x")
    evaluations = 1
    outputs = len(centre)
    columns: list[list[tuple[int, float, float, str]]] = []
    column_steps: list[list[float]] = []
    for index in range(size):
        h = _CENTRAL_FACTOR * max(abs(point[index]), scales[index])
        levels: list[_Level] = []
        start = [0] * outputs
        failures = 0
        probes = 0
        chosen: list[tuple[int, float, float, str]] | None = None
        while True:
            spent, level = _difference_level(function, point, centre, index, h)
            evaluations += spent
            if level is None:
                if spent == 0:
                    break
                failures += 1
                if failures >= _MAX_DOMAIN_FAILURES:
                    break
                inner = _CENTRAL_FACTOR * abs(point[index])
                h = inner if 0.0 < inner < 0.5 * h else 0.5 * h
                levels = []
                start = [0] * outputs
                continue
            levels.append(level)
            last = len(levels) - 1
            if last >= 2:
                for i in range(outputs):
                    now = abs(levels[last][1][i] - levels[last - 1][1][i])
                    before = abs(levels[last - 1][1][i] - levels[last - 2][1][i])
                    noise = 3.0 * levels[last - 1][2][i]
                    if last - 1 > start[i] and now > _BREAK_FACTOR * max(before, noise):
                        start[i] = last
            settled = last >= 2 and all(
                _sequence_settled(levels, start[i], i) for i in range(outputs)
            )
            full = len(levels) >= max_levels
            if not (settled or full):
                h *= 0.5
                continue
            chosen = [_select_level(levels, start[i], i) for i in range(outputs)]
            spent, probe = _difference_level(
                function, point, centre, index, _PROBE_FACTOR * h
            )
            evaluations += spent
            if probe is None and spent == 0:
                chosen = None
                break
            excess = [math.inf] * outputs
            if probe is not None:
                for i in range(outputs):
                    _, value, error, _ = chosen[i]
                    allowance = 2.0 * error + 4.0 * probe[2][i]
                    excess[i] = max(0.0, abs(probe[1][i] - value) - allowance)
            failed = [
                i
                for i in range(outputs)
                if excess[i] > 0.0 and chosen[i][3] == "plateau"
            ]
            probes += 1
            if not failed:
                break
            if full or probes >= _MAX_PROBES:
                for i in failed:
                    k, value, error, _ = chosen[i]
                    chosen[i] = (k, value, error + excess[i], "no_plateau")
                break
            for i in failed:
                start[i] = last + 1
            h *= 0.5
        if len(levels) < 2:
            raise ValueError(
                f"function has no two usable central steps for coordinate {index}"
            )
        if chosen is None:
            # The step ran out before a probe could confirm anything.
            chosen = []
            for i in range(outputs):
                k, value, error, state = _select_level(levels, start[i], i)
                chosen.append(
                    (k, value, error, "no_plateau" if state == "plateau" else state)
                )
        columns.append(chosen)
        column_steps.append([levels[entry[0]][0] for entry in chosen])
    return CheckedJacobian(
        jacobian=tuple(
            tuple(columns[j][i][1] for j in range(size)) for i in range(outputs)
        ),
        error_estimate=tuple(
            tuple(columns[j][i][2] for j in range(size)) for i in range(outputs)
        ),
        status=tuple(
            tuple(columns[j][i][3] for j in range(size)) for i in range(outputs)
        ),
        steps=tuple(
            tuple(column_steps[j][i] for j in range(size)) for i in range(outputs)
        ),
        evaluations=evaluations,
    )


@_equation("EQ-OPT-FD-002")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1, Eq. (8.8) and pp. 199-201",
    review="locator_checked",
    relation="background",
    note=(
        "Gives second-order Taylor expansion and Hessian approximation "
        "background. The function uses mixed and diagonal objective stencils."
    ),
)
@_scientific_method(
    "uncertis.central_hessian", operation="numerics.derivative.finite_difference"
)
def central_hessian(
    function: ScalarFunction,
    x: Sequence[float],
    *,
    relative_step: float = 1e-4,
    typical_scale: float | Sequence[float] | None = None,
) -> tuple[Matrix, int]:
    """Approximate a symmetric Hessian by second-order central differences.

    Args:
        function: Twice-differentiable scalar function.
        x: Finite evaluation point.
        relative_step: Step relative to ``max(|x_i|, typ_i)`` (about
            ``eps^(1/4)`` by default, the optimum for second differences).
        typical_scale: Typical magnitude of each coordinate (default ``1``).

    Returns:
        Symmetric Hessian approximation and evaluation count.

    Equation:
        [EQ-OPT-FD-002].

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

    """
    point = as_vector(x, name="x")
    size = len(point)
    steps = _difference_steps(
        point,
        factor=relative_step,
        relative_step=relative_step,
        step=None,
        typical_scale=typical_scale,
    )
    center = _finite_value(function(point), "f(x)")
    evaluations = 1
    hessian = [[0.0] * size for _ in range(size)]

    def shifted(i: int, si: float, j: int | None = None, sj: float = 0.0) -> float:
        """Evaluate the function at a point shifted along one or two axes.

        References:
            [EQ-OPT-FD-002], [REF-NOCEDAL-WRIGHT-2006, Section 8.1].

        """
        nonlocal evaluations
        moved = list(point)
        moved[i] += si * steps[i]
        if j is not None:
            moved[j] += sj * steps[j]
        evaluations += 1
        return _finite_value(function(tuple(moved)), "f(shifted x)")

    for i in range(size):
        plus = shifted(i, 1.0)
        minus = shifted(i, -1.0)
        hessian[i][i] = (plus - 2.0 * center + minus) / (steps[i] ** 2)
        for j in range(i + 1, size):
            value = (
                shifted(i, 1.0, j, 1.0)
                - shifted(i, 1.0, j, -1.0)
                - shifted(i, -1.0, j, 1.0)
                + shifted(i, -1.0, j, -1.0)
            ) / (4.0 * steps[i] * steps[j])
            hessian[i][j] = hessian[j][i] = value
    return tuple(tuple(row) for row in hessian), evaluations
