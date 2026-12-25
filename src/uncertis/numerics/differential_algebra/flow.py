"""Truncated series through explicit one-step integrators: polynomial flow maps.

An explicit Runge-Kutta step is a finite sequence of additions,
multiplications and evaluations of the right-hand side. Run on the series
``y0_i + dy_i`` instead of on numbers, the same sequence returns the state
after the step as a polynomial in the initial displacement, and after ``N``
steps the truncated Taylor expansion of the whole discrete flow
``Psi_N(y0 + dy, theta + dtheta)`` ([EQ-DA-FLOW-001]). Its first-order
coefficients are the state transition matrix of the discrete flow, its
coefficients of order ``k`` are the state transition tensor of order ``k``
divided by the factorials ([EQ-DA-STT-001]).

What is expanded is the map the integrator computes, not the flow of the
differential equation. The coefficients of the two differ by the
discretization error of the method in each coefficient, which this module
does not bound. :func:`flow_step_halving` runs the expansion on a mesh and on
the mesh with every step halved and reports the largest change of the
coefficients of each degree, with the Richardson estimate that follows from
the order of the method ([EQ-DA-FLOW-002]); that number is an estimate, valid
when the step is in the asymptotic range, and is labelled as one.

Main entry points:
    ``flow_expansion``: the Taylor map of the discrete flow in the initial
        state and, optionally, in parameters.
    ``FlowExpansion``: the map with the mesh, the method and the counts;
        ``state_transition_matrix``, ``parameter_sensitivity``,
        ``state_transition_tensor`` and ``propagate``.
    ``flow_step_halving`` and ``FlowRefinement``: the change of the
        coefficients under step halving.

Assumptions:
    The right-hand side is written with arithmetic operators, comparisons,
    ``abs`` and :class:`~uncertis.numerics.admath`, and is smooth along the
    branch it takes at the reference trajectory. The mesh is fixed before
    the expansion: it does not depend on the displacement, so the expansion
    is the derivative of a fixed sequence of steps.

Common pitfalls:
    - The mesh is not adapted to the coefficients. A mesh that resolves the
      reference trajectory can be too coarse for the high-order
      coefficients; compare with a halved mesh.
    - A polynomial flow map is accurate near the reference trajectory only.
      Nothing here estimates the distance at which it stops being so.
    - The number of coefficients per component is ``C(d + p, p)`` with ``d``
      the number of state variables plus parameters; the cost of one
      right-hand side grows with the cost of the series products in it.
    - With ``exact=True`` every time and step is taken as the rational
      number it stores, and the right-hand side must use ring and field
      operations only.

Experimental (unreleased; ADR-0561).

References:
    [EQ-DA-FLOW-001], [EQ-DA-FLOW-002], [EQ-DA-STT-001], [REF-BERZ-1999],
    [REF-HAIRER-NORSETT-WANNER-1993], [REF-PARK-SCHEERES-2006].

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.numerics.differential_algebra.maps import TaylorMap, taylor_expand
from uncertis.numerics.differential_algebra.monomials import (
    DEFAULT_MAX_COEFFICIENTS,
)
from uncertis.numerics.differential_algebra.series import (
    Coefficient,
    TruncatedSeries,
    _is_scalar,
    _to_coefficient,
)

__all__ = [
    "FLOW_METHODS",
    "FLOW_METHOD_ORDERS",
    "FlowExpansion",
    "FlowRefinement",
    "flow_expansion",
    "flow_step_halving",
]

FLOW_METHODS = ("euler", "heun", "rk4")
"""Explicit one-step methods a series can be passed through."""

FLOW_METHOD_ORDERS = {"euler": 1, "heun": 2, "rk4": 4}
"""Order of consistency of each method."""


@dataclass(frozen=True)
class FlowExpansion:
    """The Taylor map of a discrete flow, with its mesh and its counts.

    Attributes:
        map: Series of the final state, one per state component, in the
            variables ``(dy_0, ..., dy_(n-1), dtheta_0, ...)``. Its centre is
            the initial state followed by the parameters; its image is the
            final state of the reference trajectory.
        times: The mesh, from the initial to the final time.
        method: One of :data:`FLOW_METHODS`.
        state_dimension: Number ``n`` of state components.
        parameter_dimension: Number of parameters expanded with the state.
        rhs_evaluations: Evaluations of the right-hand side on series.

    Equation:
        [EQ-DA-FLOW-001].

    References:
        [REF-BERZ-1999], [REF-HAIRER-NORSETT-WANNER-1993].

    """

    map: TaylorMap
    times: tuple[Coefficient, ...]
    method: str
    state_dimension: int
    parameter_dimension: int
    rhs_evaluations: int

    @property
    @_equation("EQ-DA-FLOW-001")
    def steps(self) -> int:
        """Return the number of steps of the mesh.

        References:
            [EQ-DA-FLOW-001].

        """
        return len(self.times) - 1

    @property
    @_equation("EQ-DA-BASIS-001")
    def order(self) -> int:
        """Return the truncation order of the expansion.

        References:
            [EQ-DA-BASIS-001].

        """
        return self.map.order

    @property
    @_equation("EQ-DA-BASIS-001")
    def coefficient_count(self) -> int:
        """Return the number of coefficients each component can hold.

        References:
            [EQ-DA-BASIS-001].

        """
        return self.map.basis.size

    @property
    @_equation("EQ-DA-FLOW-001")
    def final_state(self) -> tuple[Coefficient, ...]:
        """Return the final state of the reference trajectory.

        References:
            [EQ-DA-FLOW-001].

        """
        return self.map.image

    @_equation("EQ-DA-STT-001")
    @_source("REF-PARK-SCHEERES-2006", where=None, relation="background")
    def state_transition_matrix(self) -> tuple[tuple[Coefficient, ...], ...]:
        """Return ``d y_i(t_N) / d y_j(t_0)`` of the discrete flow.

        Returns:
            ``n`` rows of ``n`` entries.

        Raises:
            ValueError: If the truncation order is zero.

        Equation:
            [EQ-DA-STT-001].

        References:
            [REF-PARK-SCHEERES-2006].

        """
        n = self.state_dimension
        return tuple(tuple(row[:n]) for row in self.map.jacobian())

    @_equation("EQ-DA-STT-001")
    @_source("REF-PARK-SCHEERES-2006", where=None, relation="background")
    def parameter_sensitivity(self) -> tuple[tuple[Coefficient, ...], ...]:
        """Return ``d y_i(t_N) / d theta_j`` of the discrete flow.

        Returns:
            ``n`` rows with one entry per parameter (empty rows when no
            parameter was expanded).

        Raises:
            ValueError: If the truncation order is zero.

        Equation:
            [EQ-DA-STT-001].

        References:
            [REF-PARK-SCHEERES-2006].

        """
        n = self.state_dimension
        return tuple(tuple(row[n:]) for row in self.map.jacobian())

    @_equation("EQ-DA-STT-001")
    @_source("REF-PARK-SCHEERES-2006", where=None, relation="background")
    def state_transition_tensor(
        self, order: int
    ) -> tuple[dict[tuple[int, ...], Coefficient], ...]:
        """Return the state transition tensor of one order.

        Entry ``i`` maps a nondecreasing tuple ``(j_1, ..., j_k)`` of state
        indices to the raw partial derivative
        ``d^k y_i(t_N) / d y_(j_1)(t_0) ... d y_(j_k)(t_0)``. The tensor is
        symmetric in the lower indices, so each entry is stored once, and
        zero entries are left out. Derivatives that involve a parameter are
        in ``map.derivative_tensor(order)``.

        Args:
            order: Order ``k`` between 1 and the truncation order.

        Returns:
            One dictionary per state component.

        Raises:
            ValueError: If ``order`` is outside the truncation.

        Equation:
            [EQ-DA-STT-001].

        References:
            [REF-PARK-SCHEERES-2006].

        """
        if isinstance(order, bool) or not isinstance(order, int):
            raise TypeError("order must be an integer")
        if not 1 <= order <= self.map.order:
            raise ValueError(
                f"order must be between 1 and the truncation order "
                f"{self.map.order}, got {order}"
            )
        n = self.state_dimension
        return tuple(
            {
                indices: value
                for indices, value in part.items()
                if all(index < n for index in indices)
            }
            for part in self.map.derivative_tensor(order)
        )

    @_equation("EQ-DA-FLOW-001")
    @_source("REF-BERZ-1999", where=None, relation="background")
    def propagate(
        self,
        state_displacement: Sequence[float | Fraction],
        parameter_displacement: Sequence[float | Fraction] | None = None,
    ) -> tuple[Coefficient, ...]:
        """Evaluate the polynomial flow map at a displaced initial condition.

        Args:
            state_displacement: ``dy`` at the initial time.
            parameter_displacement: ``dtheta``; zero when omitted.

        Returns:
            The polynomial value of the final state. Its distance from the
            final state of a trajectory started at the displaced point is
            the truncation error of the map there, which is not estimated.

        Raises:
            ValueError: If a length is wrong or an entry is not finite.

        Equation:
            [EQ-DA-FLOW-001].

        References:
            [REF-BERZ-1999].

        """
        if isinstance(state_displacement, str | bytes) or not isinstance(
            state_displacement, Sequence
        ):
            raise TypeError("state_displacement must be a sequence of real numbers")
        if len(state_displacement) != self.state_dimension:
            raise ValueError(
                f"state_displacement must have {self.state_dimension} entries, "
                f"got {len(state_displacement)}"
            )
        if parameter_displacement is None:
            zero: Coefficient = Fraction(0) if self.map.exact else 0.0
            tail: list[float | Fraction] = [zero] * self.parameter_dimension
        else:
            if isinstance(parameter_displacement, str | bytes) or not isinstance(
                parameter_displacement, Sequence
            ):
                raise TypeError(
                    "parameter_displacement must be a sequence of real numbers"
                )
            if len(parameter_displacement) != self.parameter_dimension:
                raise ValueError(
                    f"parameter_displacement must have {self.parameter_dimension} "
                    f"entries, got {len(parameter_displacement)}"
                )
            tail = list(parameter_displacement)
        return self.map.evaluate_displacement([*state_displacement, *tail])


@dataclass(frozen=True)
class FlowRefinement:
    """Two expansions of one flow, on a mesh and on the halved mesh.

    Attributes:
        coarse: Expansion on the given mesh.
        fine: Expansion on the mesh with every step halved.
        difference_by_degree: Entry ``k`` is the largest absolute difference
            between the coefficients of total degree ``k`` of the two
            expansions, over all components.
        estimate_by_degree: Entry ``k`` is ``difference_by_degree[k]`` divided
            by ``2^q - 1`` with ``q`` the order of the method: the Richardson
            estimate of the discretization error of the coefficients of
            degree ``k`` of ``fine``. It is an estimate, not a bound.
        method_order: The order ``q`` used.

    Equation:
        [EQ-DA-FLOW-002].

    References:
        [REF-HAIRER-NORSETT-WANNER-1993].

    """

    coarse: FlowExpansion
    fine: FlowExpansion
    difference_by_degree: tuple[float, ...]
    estimate_by_degree: tuple[float, ...]
    method_order: int


@_equation("EQ-DA-FLOW-001")
@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _mesh(
    times: Sequence[float | Fraction] | None,
    t0: float | Fraction,
    step: float | Fraction | None,
    steps: int | None,
    exact: bool,
) -> tuple[Coefficient, ...]:
    """Return the mesh as coefficients of the requested kind.

    Raises:
        TypeError: If an entry is not a real number or ``steps`` is not an
            integer.
        ValueError: If the description is incomplete or contradictory, a
            time is not finite, or the mesh is not strictly monotone.

    References:
        [EQ-DA-FLOW-001], project validation policy
        [REF-UNCERTIS-VALIDATION].

    """
    if times is not None:
        if step is not None or steps is not None:
            raise ValueError("give either times or step and steps, not both")
        if isinstance(times, str | bytes) or not isinstance(times, Sequence):
            raise TypeError("times must be a sequence of real numbers")
        mesh = tuple(
            _to_coefficient(value, exact, f"times[{index}]")
            for index, value in enumerate(times)
        )
        if not mesh:
            raise ValueError("times must hold at least the initial time")
    else:
        if step is None or steps is None:
            raise ValueError("give times, or both step and steps")
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeError("steps must be an integer")
        if steps < 0:
            raise ValueError(f"steps must be nonnegative, got {steps}")
        start = _to_coefficient(t0, exact, "t0")
        h = _to_coefficient(step, exact, "step")
        if h == 0:
            raise ValueError("step must not be zero")
        mesh = tuple(start + index * h for index in range(steps + 1))
    if len(mesh) > 1:
        forward = mesh[1] > mesh[0]
        for index in range(1, len(mesh)):
            ahead = mesh[index] > mesh[index - 1]
            behind = mesh[index] < mesh[index - 1]
            if not (ahead if forward else behind):
                raise ValueError(
                    "the mesh must be strictly monotone; times "
                    f"{mesh[index - 1]!r} and {mesh[index]!r} at position "
                    f"{index} are not"
                )
    return mesh


@_equation("EQ-DA-FLOW-002")
def _halved(mesh: tuple[Coefficient, ...], exact: bool) -> tuple[Coefficient, ...]:
    """Return the mesh with the midpoint of every interval inserted.

    Raises:
        ValueError: If a midpoint coincides with an end of its interval in
            floating point.

    References:
        [EQ-DA-FLOW-002].

    """
    if len(mesh) < 2:
        return mesh
    refined: list[Coefficient] = [mesh[0]]
    for left, right in zip(mesh, mesh[1:], strict=False):
        if exact:
            middle: Coefficient = (cast(Fraction, left) + cast(Fraction, right)) / 2
        else:
            middle = cast(float, left) + 0.5 * (cast(float, right) - cast(float, left))
            if middle in (left, right):
                raise ValueError(
                    f"the interval from {left!r} to {right!r} cannot be halved "
                    "in floating point"
                )
        refined.append(middle)
        refined.append(right)
    return tuple(refined)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _named_step(
    error: ArithmeticError, index: int, begin: object, end: object
) -> ArithmeticError:
    """Return the error of one step with the step named in its message.

    The series arithmetic refuses a coefficient that is not finite and a
    division by zero, without knowing where in the integration it is. The
    type of the error is kept for the two built-in kinds.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    kind: type[ArithmeticError] = (
        type(error)
        if type(error) in (OverflowError, ZeroDivisionError)
        else ArithmeticError
    )
    return kind(f"step {index} (from t = {begin} to t = {end}): {error}")


@_equation("EQ-DA-FLOW-001")
@_source("REF-BERZ-1999", where=None, relation="background")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.flow_expansion", operation="numerics.differential_algebra.taylor_flow_map"
)
def flow_expansion(
    rhs: Callable[..., Sequence[Any]],
    y0: Sequence[float | Fraction],
    *,
    order: int,
    times: Sequence[float | Fraction] | None = None,
    t0: float | Fraction = 0.0,
    step: float | Fraction | None = None,
    steps: int | None = None,
    method: str = "rk4",
    parameters: Sequence[float | Fraction] | None = None,
    exact: bool = False,
    max_degrees: Sequence[int] | None = None,
    max_coefficients: int = DEFAULT_MAX_COEFFICIENTS,
) -> FlowExpansion:
    """Expand the discrete flow of an explicit method around a trajectory.

    The state starts as the series ``y0_i + dy_i`` (and the parameters as
    ``theta_j + dtheta_j``) and is advanced over the mesh by the chosen
    method with series arithmetic. The result is the exact truncated Taylor
    expansion of the map the method computes on that mesh, up to rounding in
    floating point and without rounding with ``exact=True``.

    Args:
        rhs: ``rhs(t, y)``, or ``rhs(t, y, theta)`` when ``parameters`` is
            given. It returns one entry per state component, each a number
            or a series.
        y0: Initial state of the reference trajectory.
        order: Truncation order ``p >= 0``.
        times: The mesh, starting at the initial time and strictly
            monotone. It may come from an adaptive integration of the
            reference trajectory.
        t0: Initial time, used with ``step`` and ``steps``.
        step: Constant step (negative integrates backward).
        steps: Number of steps of size ``step``.
        method: One of :data:`FLOW_METHODS`.
        parameters: Parameters to expand together with the state.
        exact: Use exact rational coefficients.
        max_degrees: Optional largest exponent of each variable (state
            variables first, then parameters).
        max_coefficients: Largest admissible number of coefficients per
            series.

    Returns:
        The expansion with its mesh and counts.

    Raises:
        TypeError: If an argument has the wrong type or ``rhs`` returns
            something that is not a sequence of numbers and series.
        ValueError: If the mesh is not valid, ``y0`` is empty, the method is
            unknown or ``rhs`` returns the wrong number of entries.
        ArithmeticError: If a coefficient stops being finite or the right-hand
            side divides by zero; the message names the step.
        SeriesSizeError: If the series would exceed ``max_coefficients``.
        AutodiffUnsupportedError: If ``rhs`` converts a series to ``float``
            or uses a function without a series rule.

    Equation:
        [EQ-DA-FLOW-001].

    References:
        [REF-BERZ-1999], [REF-HAIRER-NORSETT-WANNER-1993].

    """
    known_number(t0, "t0")
    if method not in FLOW_METHODS:
        raise ValueError(f"method must be one of {FLOW_METHODS}, got {method!r}")
    if isinstance(y0, str | bytes) or not isinstance(y0, Sequence):
        raise TypeError("y0 must be a sequence of real numbers")
    size = len(y0)
    if size == 0:
        raise ValueError("y0 must not be empty")
    if parameters is None:
        theta: tuple[float | Fraction, ...] = ()
    else:
        if isinstance(parameters, str | bytes) or not isinstance(parameters, Sequence):
            raise TypeError("parameters must be a sequence of real numbers")
        theta = tuple(parameters)
    with_parameters = parameters is not None
    use_exact = bool(exact)
    mesh = _mesh(times, t0, step, steps, use_exact)
    evaluations = 0

    def slope(t: Coefficient, y: Sequence[Any], p: tuple[Any, ...]) -> Sequence[Any]:
        """Evaluate the right-hand side and check its shape.

        References:
            [EQ-DA-FLOW-001].

        """
        nonlocal evaluations
        value = rhs(t, tuple(y), p) if with_parameters else rhs(t, tuple(y))
        evaluations += 1
        if isinstance(value, str | bytes) or not isinstance(value, Sequence):
            raise TypeError(
                "rhs must return a sequence with one entry per state component, "
                f"got {type(value).__name__}"
            )
        if len(value) != size:
            raise ValueError(f"rhs returned {len(value)} entries for a state of {size}")
        for index, entry in enumerate(value):
            if not isinstance(entry, TruncatedSeries) and not _is_scalar(entry):
                raise TypeError(
                    f"rhs entry {index} must be a number or a series, got "
                    f"{type(entry).__name__}"
                )
        return value

    def one_step(
        index: int, y: list[Any], p: tuple[Any, ...], two: Coefficient
    ) -> list[Any]:
        """Return the state after step ``index`` of the mesh.

        References:
            [EQ-DA-FLOW-001], [REF-HAIRER-NORSETT-WANNER-1993].

        """
        t = mesh[index - 1]
        h = mesh[index] - t
        k1 = slope(t, y, p)
        if method == "euler":
            y = [a + h * k for a, k in zip(y, k1, strict=True)]
        elif method == "heun":
            k2 = slope(mesh[index], [a + h * k for a, k in zip(y, k1, strict=True)], p)
            half = h / two
            y = [a + half * (k + q) for a, k, q in zip(y, k1, k2, strict=True)]
        else:
            half = h / two
            middle = t + half
            k2 = slope(middle, [a + half * k for a, k in zip(y, k1, strict=True)], p)
            k3 = slope(middle, [a + half * k for a, k in zip(y, k2, strict=True)], p)
            k4 = slope(mesh[index], [a + h * k for a, k in zip(y, k3, strict=True)], p)
            sixth = h / (Fraction(6) if use_exact else 6.0)
            y = [
                a + sixth * (k + two * q + two * r + s)
                for a, k, q, r, s in zip(y, k1, k2, k3, k4, strict=True)
            ]
        return y

    def advance(variables: tuple[TruncatedSeries, ...]) -> list[Any]:
        """Advance the series state over the mesh.

        References:
            [EQ-DA-FLOW-001], [REF-HAIRER-NORSETT-WANNER-1993].

        """
        y: list[Any] = list(variables[:size])
        p = tuple(variables[size:])
        two: Coefficient = Fraction(2) if use_exact else 2.0
        for index in range(1, len(mesh)):
            try:
                y = one_step(index, y, p, two)
            except ArithmeticError as error:
                raise _named_step(error, index, mesh[index - 1], mesh[index]) from error
        return y

    expansion = taylor_expand(
        advance,
        [*y0, *theta],
        order,
        max_degrees=max_degrees,
        exact=use_exact,
        max_coefficients=max_coefficients,
    )
    return FlowExpansion(
        map=expansion,
        times=mesh,
        method=method,
        state_dimension=size,
        parameter_dimension=len(theta),
        rhs_evaluations=evaluations,
    )


@_equation("EQ-DA-FLOW-002")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where=None, relation="background")
@_scientific_method(
    "uncertis.flow_step_halving",
    operation="numerics.differential_algebra.flow_error_estimate",
)
def flow_step_halving(
    rhs: Callable[..., Sequence[Any]],
    y0: Sequence[float | Fraction],
    *,
    order: int,
    times: Sequence[float | Fraction] | None = None,
    t0: float | Fraction = 0.0,
    step: float | Fraction | None = None,
    steps: int | None = None,
    method: str = "rk4",
    parameters: Sequence[float | Fraction] | None = None,
    exact: bool = False,
    max_degrees: Sequence[int] | None = None,
    max_coefficients: int = DEFAULT_MAX_COEFFICIENTS,
) -> FlowRefinement:
    """Expand a flow on a mesh and on the halved mesh, and compare them.

    For a method of order ``q`` whose error in a coefficient behaves as
    ``C h^q`` on the two meshes, the coefficients of the finer expansion are
    wrong by about the difference of the two divided by ``2^q - 1``. The
    function reports that quotient for each total degree. It is the usual
    Richardson estimate: reliable when both meshes are in the asymptotic
    range of the method, and not a bound.

    Args:
        rhs: As in :func:`flow_expansion`.
        y0: Initial state of the reference trajectory.
        order: Truncation order.
        times: The coarse mesh.
        t0: Initial time, used with ``step`` and ``steps``.
        step: Constant step of the coarse mesh.
        steps: Number of coarse steps.
        method: One of :data:`FLOW_METHODS`.
        parameters: Parameters to expand together with the state.
        exact: Use exact rational coefficients.
        max_degrees: Optional largest exponent of each variable.
        max_coefficients: Largest admissible number of coefficients per
            series.

    Returns:
        Both expansions and the comparison by degree.

    Raises:
        ValueError: If the mesh has no step, or as :func:`flow_expansion`.

    Equation:
        [EQ-DA-FLOW-002].

    References:
        [REF-HAIRER-NORSETT-WANNER-1993].

    """
    use_exact = bool(exact)
    mesh = _mesh(times, t0, step, steps, use_exact)
    if len(mesh) < 2:
        raise ValueError("step halving needs a mesh with at least one step")
    coarse = flow_expansion(
        rhs,
        y0,
        order=order,
        times=mesh,
        method=method,
        parameters=parameters,
        exact=use_exact,
        max_degrees=max_degrees,
        max_coefficients=max_coefficients,
    )
    fine = flow_expansion(
        rhs,
        y0,
        order=order,
        times=_halved(mesh, use_exact),
        method=method,
        parameters=parameters,
        exact=use_exact,
        max_degrees=max_degrees,
        max_coefficients=max_coefficients,
    )
    basis = fine.map.basis.meet(coarse.map.basis)
    differences = [0.0] * (basis.order + 1)
    for left, right in zip(coarse.map.components, fine.map.components, strict=True):
        first = left.coefficients()
        second = right.coefficients()
        for alpha in set(first) | set(second):
            if not basis.contains(alpha):
                continue
            gap = abs(float(second.get(alpha, 0)) - float(first.get(alpha, 0)))
            degree = sum(alpha)
            differences[degree] = max(differences[degree], gap)
    q = FLOW_METHOD_ORDERS[method]
    scale = float(2**q - 1)
    return FlowRefinement(
        coarse=coarse,
        fine=fine,
        difference_by_degree=tuple(differences),
        estimate_by_degree=tuple(value / scale for value in differences),
        method_order=q,
    )
