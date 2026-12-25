"""Equilibria in dependence on a parameter, with their bifurcations.

An equilibrium ``f(x, p) = 0`` moves with the parameter and changes its
stability when an eigenvalue of the Jacobian matrix crosses the imaginary axis.
:func:`continue_equilibria` follows the branch through folds, locates folds,
Hopf points and branch points ([EQ-DYN-EQ-001]) and evaluates the coefficient of
the normal form of folds and Hopf points ([EQ-DYN-NF-001], [EQ-DYN-NF-002]).
The sign of the coefficient of a Hopf point says whether the periodic orbits
that are born there are stable. All derivatives come from the recorded program,
none from differences.

Main entry points:
    ``find_equilibrium``: Newton's method from a guess.
    ``continue_equilibria``: the branch with its bifurcations.
    ``hopf_coefficient``, ``fold_coefficient``: normal forms at a given point.

Assumptions:
    ``f`` is written with operators and :class:`~uncertis.numerics.admath` and is
    three times differentiable.

Common pitfalls:
    - A pair of real eigenvalues ``+a`` and ``-a`` gives the same test function
      as a Hopf point. It is reported as ``neutral_saddle``, which is no
      bifurcation.
    - The size of the Hopf coefficient depends on the scaling of the
      eigenvector; only its sign has a meaning of its own.

References:
    [EQ-DYN-EQ-001], [EQ-DYN-NF-001], [EQ-DYN-NF-002], [REF-KUZNETSOV-2004],
    [REF-GUCKENHEIMER-HOLMES-1983].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, known_number
from uncertis.dynamics.continuation import (
    ContinuationError,
    CurvePoint,
    _eliminate,
    trace_curve,
)
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.recurrences import TaylorRecurrence
from uncertis.numerics.linalg import balance, eigen_nonsymmetric
from uncertis.numerics.linalg.nonsymmetric import _complex_solve, typical_sizes

__all__ = [
    "Bifurcation",
    "Equilibrium",
    "EquilibriumBranch",
    "continue_equilibria",
    "find_equilibrium",
    "fold_coefficient",
    "hopf_coefficient",
]

ParametricField = Callable[[Sequence[Any], Any], Sequence[Any]]
Complex = list[complex]


@dataclass(frozen=True, slots=True)
class Equilibrium:
    """An equilibrium with the eigenvalues of its Jacobian matrix.

    Attributes:
        state: The point.
        parameter: Value of the parameter.
        eigenvalues: By decreasing real part.

    References:
        [EQ-DYN-EQ-001], [REF-KUZNETSOV-2004].

    """

    state: tuple[float, ...]
    parameter: float
    eigenvalues: tuple[complex, ...]

    @property
    @_source("REF-KUZNETSOV-2004", where=None, relation="background")
    def unstable(self) -> int:
        """Return the number of eigenvalues with a positive real part.

        References:
            [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

        """
        return sum(1 for v in self.eigenvalues if v.real > 0.0)

    @property
    @_source("REF-KUZNETSOV-2004", where=None, relation="background")
    def stable(self) -> bool:
        """Return whether all eigenvalues have a negative real part.

        References:
            [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

        """
        return all(v.real < 0.0 for v in self.eigenvalues)


@dataclass(frozen=True, slots=True)
class Bifurcation:
    """A special point of a branch.

    Attributes:
        kind: ``"fold"``, ``"hopf"``, ``"branch"`` or ``"neutral_saddle"``.
        equilibrium: The equilibrium there.
        coefficient: Normal form coefficient of a fold or a Hopf point. A Hopf
            point with a negative value is supercritical: the periodic orbits
            are stable within the centre manifold.
        frequency: Imaginary part of the critical pair at a Hopf point.
        vector: Critical eigenvector of a Hopf point.
        other_direction: At a branch point the direction of the second branch
            in ``(x, p)``.

    References:
        [EQ-DYN-EQ-001], [REF-KUZNETSOV-2004].

    """

    kind: str
    equilibrium: Equilibrium
    coefficient: float | None = None
    frequency: float | None = None
    vector: tuple[complex, ...] | None = None
    other_direction: tuple[float, ...] | None = None

    @_equation("EQ-DYN-NF-002")
    def periodic_guess(self, amplitude: float) -> tuple[tuple[float, ...], float]:
        """Return a state and a period near the orbits born at a Hopf point.

        Args:
            amplitude: Distance from the equilibrium.

        Raises:
            ValueError: If this is not a Hopf point.

        References:
            [EQ-DYN-NF-002]. The linear oscillation is evaluated.

        """
        if self.frequency is None or self.vector is None:
            raise ValueError("only a Hopf point gives birth to periodic orbits")
        size = math.sqrt(sum(v.real**2 for v in self.vector)) or 1.0
        state = tuple(
            x + amplitude * v.real / size
            for x, v in zip(self.equilibrium.state, self.vector, strict=True)
        )
        return state, math.tau / self.frequency


@dataclass(frozen=True, slots=True)
class EquilibriumBranch:
    """A branch of equilibria.

    Attributes:
        equilibria: The points in the order of the branch.
        bifurcations: The special points in the same order.
        message: Why the tracing ended.

    References:
        [EQ-DYN-EQ-001], [REF-KUZNETSOV-2004].

    """

    equilibria: tuple[Equilibrium, ...]
    bifurcations: tuple[Bifurcation, ...]
    message: str


class _Family:
    """The recorded field with its derivatives at a point.

    References:
        [EQ-DYN-EQ-001].

    """

    @_source("REF-KUZNETSOV-2004", where=None, relation="background")
    def __init__(self, function: ParametricField, dimension: int) -> None:
        """Record the field with the parameter as last input.

        Raises:
            ValueError: If the numbers of values and states differ.

        References:
            [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

        """
        n = self.dimension = dimension
        self.program: Program = trace_program(
            lambda z: tuple(function(z[:n], z[n])), n + 1
        )
        if len(self.program.outputs) != n:
            raise ValueError("the field needs one value per state")
        self.slopes = self.program.jacobian()
        self.recurrence = TaylorRecurrence(self.program)

    @_equation("EQ-DYN-EQ-001")
    @_source("REF-KUZNETSOV-2004", where=None, relation="background")
    def settled(
        self,
        guess: Sequence[float],
        parameter: float,
        tolerance: float = 1e-12,
        max_iterations: int = 50,
    ) -> list[float]:
        """Return the equilibrium near a guess for one value of the parameter.

        Raises:
            ContinuationError: If Newton's method does not converge.

        References:
            [EQ-DYN-EQ-001], [REF-KUZNETSOV-2004].

        """
        n = self.dimension
        x = [float(v) for v in guess]
        first = [abs(v) for v in x]
        previous = math.inf
        for _ in range(max_iterations):
            values, rows = self.problem([*x, parameter])
            square = [row[:n] for row in rows]
            move = _eliminate(square, values)
            x = [a - d for a, d in zip(x, move, strict=True)]
            if not all(map(math.isfinite, x)):
                break
            if all(abs(d) <= tolerance * abs(v) for d, v in zip(move, x, strict=True)):
                return x
            # A state that is zero in the solution never meets the first test.
            largest = [max(abs(v), a) for v, a in zip(x, first, strict=True)]
            sizes = typical_sizes(largest, square)
            change = max(abs(d) / s for d, s in zip(move, sizes, strict=True))
            if change <= 1e-15 or 0.5 * previous <= change <= 1e-9:
                return x
            previous = change
        raise ContinuationError("Newton's method found no equilibrium")

    @_equation("EQ-DYN-EQ-001")
    def problem(self, u: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return the field and its derivatives in ``(x, p)``.

        References:
            [EQ-DYN-EQ-001]. The programs are evaluated.

        """
        n = self.dimension
        flat = [float(v) for v in self.slopes.evaluate(u)]
        return (
            [float(v) for v in self.program.evaluate(u)],
            [flat[(n + 1) * i : (n + 1) * (i + 1)] for i in range(n)],
        )

    @_equation("EQ-DYN-EQ-001")
    def equilibrium(self, u: Sequence[float]) -> Equilibrium:
        """Return the equilibrium at ``u = (x, p)`` with its eigenvalues.

        References:
            [EQ-DYN-EQ-001]. The eigenvalues of ``f_x`` are computed.

        """
        n = self.dimension
        rows = [row[:n] for row in self.problem(u)[1]]
        values = eigen_nonsymmetric(rows)[0]
        return Equilibrium(
            tuple(u[:n]), u[n], tuple(sorted(values, key=lambda v: (-v.real, v.imag)))
        )

    @_equation("EQ-DYN-NF-001")
    def along(
        self, u: Sequence[float], direction: Sequence[float]
    ) -> list[list[float]]:
        """Return the Taylor coefficients 0 to 3 of ``f(x + t d, p)``.

        References:
            [EQ-DYN-NF-001]. The recurrences are run along a line.

        """
        run = self.recurrence
        run.start(u)
        for k in range(1, 4):
            for i, series in enumerate(run.inputs):
                slope = direction[i] if i < self.dimension else 0.0
                series.append(slope if k == 1 else 0.0)
            run.advance(k)
        return [
            [float(c[k]) if k < len(c) else 0.0 for c in run.outputs] for k in range(4)
        ]

    @_equation("EQ-DYN-NF-001")
    def second(
        self, u: Sequence[float], a: Complex, b: Complex, units: Sequence[float]
    ) -> Complex:
        """Return the second derivative ``B(a, b)`` for complex vectors.

        Both vectors are brought to the same length, measured in the units of the
        states; otherwise the sum and the difference would lose the shorter one.

        References:
            [EQ-DYN-NF-001]. The polarization formula is evaluated.

        """
        size_a, size_b = (
            max(abs(v) / d for v, d in zip(vector, units, strict=True)) or 1.0
            for vector in (a, b)
        )

        @_equation("EQ-DYN-NF-001")
        def real(x: Sequence[float], y: Sequence[float]) -> list[float]:
            """Return ``B(x, y)`` for real vectors.

            References:
                [EQ-DYN-NF-001]. Two lines are used.

            """
            plus = self.along(u, [p + q for p, q in zip(x, y, strict=True)])[2]
            minus = self.along(u, [p - q for p, q in zip(x, y, strict=True)])[2]
            return [0.5 * (p - q) for p, q in zip(plus, minus, strict=True)]

        ar, ai = [v.real / size_a for v in a], [v.imag / size_a for v in a]
        br, bi = [v.real / size_b for v in b], [v.imag / size_b for v in b]
        rr, ii, ri, ir = real(ar, br), real(ai, bi), real(ar, bi), real(ai, br)
        both = size_a * size_b
        return [
            both * complex(p - q, r + s)
            for p, q, r, s in zip(rr, ii, ri, ir, strict=True)
        ]

    @_equation("EQ-DYN-NF-002")
    def third(self, u: Sequence[float], q: Complex) -> Complex:
        """Return the third derivative ``C(q, q, conj q)``.

        With ``q = x + i y`` it equals ``C(x, x, x) + C(x, y, y) + i (C(x, x, y)
        + C(y, y, y))``.

        References:
            [EQ-DYN-NF-002]. The polarization formula is evaluated.

        """
        x, y = [v.real for v in q], [v.imag for v in q]
        cx, cy = self.along(u, x)[3], self.along(u, y)[3]
        plus = self.along(u, [a + b for a, b in zip(x, y, strict=True)])[3]
        minus = self.along(u, [a - b for a, b in zip(x, y, strict=True)])[3]
        # c(d) = C(d, d, d)/6 and c(x + y) +- c(x - y) give the mixed terms.
        xyy = [(p + m - 2.0 * a) for p, m, a in zip(plus, minus, cx, strict=True)]
        xxy = [(p - m - 2.0 * b) for p, m, b in zip(plus, minus, cy, strict=True)]
        return [
            complex(6.0 * a + r, 6.0 * b + s)
            for a, b, r, s in zip(cx, cy, xyy, xxy, strict=True)
        ]


@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def _product(p: Sequence[complex], v: Sequence[complex]) -> complex:
    """Return ``sum conj(p_i) v_i``.

    References:
        [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

    """
    return sum((a.conjugate() * b for a, b in zip(p, v, strict=True)), 0j)


@_equation("EQ-DYN-NF-001")
def _critical_pair(
    rows: Sequence[Sequence[float]], target: complex
) -> tuple[complex, Complex, Complex]:
    """Return the eigenvalue nearest to a target with right and left vectors.

    The right vector has unit length and the left one the product one with it. Both
    are computed for the balanced matrix, in which the units of the states cancel.

    References:
        [EQ-DYN-NF-001]. The eigenvectors of ``A`` and ``A'`` are computed.

    """
    balanced, units = balance(rows)
    values, vectors = eigen_nonsymmetric(balanced)
    k = min(range(len(values)), key=lambda i: abs(values[i] - target))
    transposed = [list(row) for row in zip(*balanced, strict=True)]
    others, lefts = eigen_nonsymmetric(transposed)
    want = values[k].conjugate()
    j = min(range(len(others)), key=lambda i: abs(others[i] - want))
    if abs(_product(lefts[j], vectors[k])) < 1e-12:
        raise ContinuationError("the critical eigenvalue is not simple")
    top = max(abs(v) * d for v, d in zip(vectors[k], units, strict=True))
    q = [v * (d / top) for v, d in zip(vectors[k], units, strict=True)]
    length = math.sqrt(math.fsum(abs(v) ** 2 for v in q))
    q = [v / length for v in q]
    p = [v * (top / d) for v, d in zip(lefts[j], units, strict=True)]
    scale = _product(p, q).conjugate()
    return values[k], q, [v / scale for v in p]


@_equation("EQ-DYN-EQ-001")
def turning(value: complex, values: Sequence[complex]) -> bool:
    """Return whether an eigenvalue belongs to a complex pair.

    A computed real eigenvalue can have an imaginary part from rounding, which is
    small against it or against the largest eigenvalue.

    References:
        [EQ-DYN-EQ-001]. The imaginary part is compared.

    """
    size = max(map(abs, values))
    return abs(value.imag) > max(1e-8 * abs(value), 1e-12 * size)


@_equation("EQ-DYN-NF-001")
@_source("REF-KUZNETSOV-2004", where="Section 5.4", relation="background")
def fold_coefficient(
    function: ParametricField, state: Sequence[float], parameter: float
) -> float:
    """Return the quadratic coefficient ``p'B(q, q)/2`` at a fold.

    On the centre manifold the motion is ``w' = a w^2 + ...`` with ``w`` measured
    along the unit null vector ``q``. A value of zero means a cusp.

    Args:
        function: ``f(x, p)``.
        state: The equilibrium.
        parameter: Value of the parameter.

    Raises:
        ValueError: If a number is missing or infinite.

    Equation:
        [EQ-DYN-NF-001].

    References:
        [EQ-DYN-NF-001], [REF-KUZNETSOV-2004, Section 5.4].

    """
    finite_entries((*state, parameter), "state and parameter")
    return _fold(_Family(function, len(state)), [*state, parameter])


@_equation("EQ-DYN-NF-001")
def _fold(family: _Family, u: Sequence[float]) -> float:
    """Return the coefficient of a fold for a recorded field.

    References:
        [EQ-DYN-NF-001]. The form is evaluated on the null vector.

    """
    n = family.dimension
    rows = [row[:n] for row in family.problem(u)[1]]
    _, q, p = _critical_pair(rows, 0j)
    return 0.5 * _product(p, family.second(u, q, q, balance(rows)[1])).real


@_equation("EQ-DYN-NF-002")
@_source("REF-KUZNETSOV-2004", where="Section 5.4, Eq. (5.62)", relation="background")
def hopf_coefficient(
    function: ParametricField, state: Sequence[float], parameter: float
) -> tuple[float, float]:
    """Return the first Lyapunov coefficient and the frequency at a Hopf point.

    Args:
        function: ``f(x, p)``.
        state: The equilibrium.
        parameter: Value of the parameter.

    Returns:
        The coefficient and the frequency. A negative coefficient means a
        supercritical bifurcation.

    Raises:
        ContinuationError: If there is no simple complex pair near the
            imaginary axis.

    Equation:
        [EQ-DYN-NF-002].

    References:
        [EQ-DYN-NF-002], [REF-KUZNETSOV-2004, Section 5.4, Eq. (5.62)].

    """
    family = _Family(function, len(state))
    coefficient, frequency, _ = _hopf(family, [*state, parameter])
    return coefficient, frequency


@_equation("EQ-DYN-NF-002")
def _hopf(family: _Family, u: Sequence[float]) -> tuple[float, float, Complex]:
    """Return coefficient, frequency and eigenvector for a recorded field.

    Raises:
        ContinuationError: If no complex pair is near the imaginary axis.

    References:
        [EQ-DYN-NF-002]. The formula of the first Lyapunov coefficient.

    """
    n = family.dimension
    rows = [row[:n] for row in family.problem(u)[1]]
    values = eigen_nonsymmetric(rows)[0]
    pairs = [v for v in values if v.imag > 0.0 and turning(v, values)]
    if not pairs:
        raise ContinuationError("there is no complex pair of eigenvalues")
    target = min(pairs, key=lambda v: abs(v.real))
    value, q, p = _critical_pair(rows, target)
    omega = value.imag
    conjugate = [v.conjugate() for v in q]
    balanced, units = balance(rows)

    @_equation("EQ-DYN-NF-002")
    def solved(shift: complex, sign: float, right: Complex) -> Complex:
        """Return ``(shift I + sign A)^(-1) b`` from the balanced matrix.

        References:
            [EQ-DYN-NF-002]. A linear system is solved.

        """
        matrix = [
            [(shift if i == j else 0j) + sign * v for j, v in enumerate(row)]
            for i, row in enumerate(balanced)
        ]
        scaled = [b / d for b, d in zip(right, units, strict=True)]
        return [
            v * d for v, d in zip(_complex_solve(matrix, scaled), units, strict=True)
        ]

    middle = solved(0j, 1.0, family.second(u, q, conjugate, units))
    double = solved(2j * omega, -1.0, family.second(u, q, q, units))
    total = (
        _product(p, family.third(u, q))
        - 2.0 * _product(p, family.second(u, q, middle, units))
        + _product(p, family.second(u, conjugate, double, units))
    )
    return total.real / (2.0 * omega), omega, q


@_equation("EQ-DYN-EQ-001")
def _pair_sums(values: Sequence[complex]) -> float:
    """Return the product of the sums of all pairs of eigenvalues, scaled.

    References:
        [EQ-DYN-EQ-001]. It vanishes at a Hopf point.

    """
    size = max(map(abs, values)) or 1.0
    product = 1.0 + 0j
    for i, a in enumerate(values):
        for b in values[:i]:
            product *= (a + b) / size
    return product.real


@_equation("EQ-DYN-EQ-001")
@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def find_equilibrium(
    function: ParametricField,
    guess: Sequence[float],
    parameter: float = 0.0,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 50,
) -> Equilibrium:
    """Return an equilibrium near a guess by Newton's method.

    Args:
        function: ``f(x, p)``.
        guess: Approximate state.
        parameter: Value of the parameter.
        tolerance: Size of the last Newton step relative to the state.
        max_iterations: Largest number of iterations.

    Raises:
        ContinuationError: If the iteration does not converge.

    Equation:
        [EQ-DYN-EQ-001].

    References:
        [EQ-DYN-EQ-001], [REF-KUZNETSOV-2004].

    """
    known_number(tolerance, "tolerance")
    family = _Family(function, len(guess))
    state = family.settled(guess, parameter, tolerance, max_iterations)
    return family.equilibrium([*state, parameter])


@_equation("EQ-DYN-EQ-001")
@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def _settled(family: _Family, state: list[float], parameter: float) -> list[float]:
    """Return the equilibrium near a guess without a change of the parameter.

    The first point of a curve is found in a plane across the curve. From a poor
    guess this moves the parameter too, even out of the wanted range. A point that
    is an equilibrium already is kept, because a branch point has no unique
    solution. So is a guess from which Newton's method fails, as beside a fold.

    References:
        [EQ-DYN-EQ-001], [REF-KUZNETSOV-2004].

    """
    values, rows = family.problem([*state, parameter])
    size = max(
        math.fsum(abs(a) * max(abs(v), 1.0) for a, v in zip(row, state, strict=False))
        for row in rows
    )
    if max(map(abs, values)) <= 1e-8 * size:
        return state
    try:
        return family.settled(state, parameter)
    except (ArithmeticError, ValueError):
        return state


@_equation("EQ-DYN-EQ-001")
@_equation("EQ-DYN-CONT-001")
@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def continue_equilibria(
    function: ParametricField,
    state: Sequence[float],
    parameter: float,
    *,
    parameter_range: tuple[float, float],
    direction: float | Sequence[float] = 1.0,
    step: float = 0.05,
    max_step: float = 0.2,
    max_points: int = 400,
    scale: Sequence[float] | None = None,
) -> EquilibriumBranch:
    """Follow equilibria of ``x' = f(x, p)`` and locate their bifurcations.

    Args:
        function: ``f(x, p)``.
        state: Approximate equilibrium.
        parameter: Its parameter.
        parameter_range: The tracing ends outside of this interval.
        direction: ``1`` or ``-1`` starts toward larger or smaller parameters; a
            vector in ``(x, p)`` starts along it, for example the
            ``other_direction`` of a branch point.
        step: First step of the arc length in ``(x, p)``.
        max_step: Largest step.
        max_points: Largest number of points.
        scale: Typical sizes of ``(x, p)``.

    Returns:
        The equilibria with their eigenvalues and the bifurcations.

    Raises:
        ContinuationError: If there is no equilibrium near ``state``.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-EQ-001], [EQ-DYN-CONT-001].

    References:
        [EQ-DYN-EQ-001], [EQ-DYN-CONT-001], [REF-KUZNETSOV-2004].

    """
    n = len(state)
    low, high = parameter_range
    if not low <= parameter <= high:
        raise ValueError("parameter must lie in parameter_range")
    family = _Family(function, n)
    toward = (
        [0.0] * n + [float(direction)]
        if isinstance(direction, int | float)
        else list(direction)
    )
    start = [float(v) for v in state]
    if isinstance(direction, int | float):
        start = _settled(family, start, parameter)
    curve = trace_curve(
        family.problem,
        [*start, parameter],
        direction=toward,
        step=step,
        max_step=max_step,
        max_points=max_points,
        scale=scale,
        stop=lambda point: not low <= point.point[n] <= high,
        tests={
            "fold": lambda point: point.tangent[n],
            "pair": lambda point: _pair_sums(
                family.equilibrium(point.point).eigenvalues
            ),
        },
    )
    found = []
    for event in curve.events:
        found.append(
            _classify(family, event.kind, event.location, event.other_direction)
        )
    return EquilibriumBranch(
        equilibria=tuple(family.equilibrium(p.point) for p in curve.points),
        bifurcations=tuple(b for b in found if low <= b.equilibrium.parameter <= high),
        message=curve.message,
    )


@_equation("EQ-DYN-EQ-001")
def _classify(
    family: _Family,
    kind: str,
    point: CurvePoint,
    other: tuple[float, ...] | None,
) -> Bifurcation:
    """Return the bifurcation that belongs to a located event.

    References:
        [EQ-DYN-EQ-001]. The normal form coefficient is attached.

    """
    where = family.equilibrium(point.point)
    if kind == "fold":
        try:
            return Bifurcation("fold", where, coefficient=_fold(family, point.point))
        except ContinuationError:
            return Bifurcation("fold", where)
    if kind == "branch":
        return Bifurcation("branch", where, other_direction=other)
    # The pair whose sum is closest to zero is real or complex.
    values = where.eigenvalues
    pairs = [(a, b) for i, a in enumerate(values) for b in values[:i]]
    a, b = min(pairs, key=lambda pair: abs(pair[0] + pair[1]))
    if not turning(a, values):
        return Bifurcation("neutral_saddle", where)
    coefficient, frequency, q = _hopf(family, point.point)
    return Bifurcation(
        "hopf", where, coefficient=coefficient, frequency=frequency, vector=tuple(q)
    )
