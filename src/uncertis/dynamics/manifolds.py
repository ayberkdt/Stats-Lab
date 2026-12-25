"""Stable and unstable manifolds of equilibria and periodic orbits.

The solutions that approach an unstable orbit forward or backward in time form
surfaces that guide all others nearby. Near an equilibrium such a surface is
computed as a polynomial ``x = P(s)`` on which the flow is linear, ``s' = L s``
([EQ-DYN-MAN-001]). The coefficients follow degree by degree from linear
systems, and the defect of the equation says how far the polynomial can be
trusted. The rest of the manifold is reached by integration from its boundary.
For a periodic orbit the eigenvector of the derivative over one period is
carried along the orbit and gives the starting points of a tube
([EQ-DYN-MAN-002]).

Main entry points:
    ``parameterize_manifold``: polynomial chart of an equilibrium's manifold.
    ``orbit_manifold_seeds``: starting points on the tube of a periodic orbit.

Assumptions:
    The equilibrium is hyperbolic in the chosen directions, and no sum of
    multiples of the chosen eigenvalues equals another eigenvalue (no
    resonance).

Common pitfalls:
    - The stable manifold is reached by integration *backward* in time.
    - The seeds of a tube lie off the manifold by the square of ``distance``.
      Too small a distance costs time, during which rounding errors grow.

References:
    [EQ-DYN-MAN-001], [EQ-DYN-MAN-002], [REF-CABRE-FONTICH-DELALLAVE-2005],
    [REF-HARO-ETAL-2016], [REF-KOON-ETAL-2000].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number, positive_real
from uncertis.dynamics.continuation import ContinuationError, _eliminate
from uncertis.dynamics.equilibria import turning
from uncertis.dynamics.orbits import PeriodicOrbit
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.differential_algebra.monomials import (
    MonomialBasis,
    monomial_basis,
)
from uncertis.numerics.differential_algebra.series import TruncatedSeries
from uncertis.numerics.linalg import eigen_nonsymmetric
from uncertis.numerics.ode.taylor_series import TaylorFlow

__all__ = ["ManifoldChart", "orbit_manifold_seeds", "parameterize_manifold"]


@dataclass(frozen=True, slots=True)
class ManifoldChart:
    """A piece of an invariant manifold as a polynomial ``x = P(s)``.

    Attributes:
        equilibrium: The point ``P(0)``.
        eigenvalues: The eigenvalues of the directions.
        dynamics: The matrix ``L`` of the motion ``s' = L s`` on the chart.
        polynomials: One truncated series per state in ``s``.
        program: The recorded field, for the defect.

    References:
        [EQ-DYN-MAN-001], [REF-HARO-ETAL-2016].

    """

    equilibrium: tuple[float, ...]
    eigenvalues: tuple[complex, ...]
    dynamics: tuple[tuple[float, ...], ...]
    polynomials: tuple[TruncatedSeries, ...]
    program: Program

    @_equation("EQ-DYN-MAN-001")
    def point(self, s: Sequence[float]) -> tuple[float, ...]:
        """Return the state ``P(s)``.

        References:
            [EQ-DYN-MAN-001]. The polynomials are evaluated.

        """
        return tuple(float(p.evaluate(s)) for p in self.polynomials)

    @_equation("EQ-DYN-MAN-001")
    def coordinates(self, s: Sequence[float], time: float) -> tuple[float, ...]:
        """Return ``exp(L t) s``, the chart coordinates after a time.

        References:
            [EQ-DYN-MAN-001]. The linear motion is evaluated in closed form.

        """
        if len(s) == 1:
            return (s[0] * math.exp(self.dynamics[0][0] * time),)
        a, b = self.dynamics[0]
        c, d = self.dynamics[1]
        if b == 0.0 and c == 0.0:
            return (s[0] * math.exp(a * time), s[1] * math.exp(d * time))
        size = math.exp(a * time)
        turn = -b * time
        cosine, sine = math.cos(turn), math.sin(turn)
        return (
            size * (cosine * s[0] - sine * s[1]),
            size * (sine * s[0] + cosine * s[1]),
        )

    @_equation("EQ-DYN-MAN-001")
    def defect(self, s: Sequence[float]) -> float:
        """Return the largest component of ``f(P(s)) - DP(s) L s``.

        References:
            [EQ-DYN-MAN-001]. The equation of invariance is evaluated.

        """
        velocity = [float(v) for v in self.program.evaluate(self.point(s))]
        rate = [math.fsum(map(mul, row, s)) for row in self.dynamics]
        worst = 0.0
        for v, p in zip(velocity, self.polynomials, strict=True):
            slope = math.fsum(
                float(p.differentiate(j).evaluate(s)) * r for j, r in enumerate(rate)
            )
            worst = max(worst, abs(v - slope))
        return worst

    @_equation("EQ-DYN-MAN-001")
    def boundary(
        self, count: int = 64, radius: float = 1.0
    ) -> tuple[tuple[float, ...], ...]:
        """Return states on the image of a circle, or of its two ends.

        Args:
            count: Number of points for a two-dimensional manifold.
            radius: Radius in the coordinates ``s``.

        References:
            [EQ-DYN-MAN-001]. The polynomials are evaluated on the circle.

        """
        if len(self.dynamics) == 1:
            return (self.point((radius,)), self.point((-radius,)))
        angles = [math.tau * k / count for k in range(count)]
        return tuple(
            self.point((radius * math.cos(a), radius * math.sin(a))) for a in angles
        )


@_equation("EQ-DYN-MAN-001")
@_source("REF-CABRE-FONTICH-DELALLAVE-2005", where=None, relation="background")
@_source("REF-HARO-ETAL-2016", where="Chapter 2", relation="background")
def parameterize_manifold(
    function: Callable[[Sequence[Any]], Sequence[Any]],
    equilibrium: Sequence[float],
    *,
    stable: bool,
    order: int = 12,
    count: int | None = None,
    tolerance: float = 1e-12,
) -> ManifoldChart:
    """Return the stable or unstable manifold of an equilibrium near it.

    Args:
        function: ``f(x)`` with ``f(x*) = 0``.
        equilibrium: The point ``x*``.
        stable: Use the eigenvalues with a negative real part, otherwise those
            with a positive one.
        order: Degree of the polynomials.
        count: Dimension, one or two; by default all chosen eigenvalues. With a
            smaller number the strongest directions are taken.
        tolerance: The coordinates are scaled so that on the unit circle the
            neglected terms of every state are estimated by this fraction of its
            first terms. A chart whose series ends is scaled to the length one.

    Returns:
        The chart; it should be used for ``|s| <= 1``.

    Raises:
        ContinuationError: If there is a resonance or the dimension is neither
            one nor two.

    Equation:
        [EQ-DYN-MAN-001].

    References:
        [EQ-DYN-MAN-001], [REF-CABRE-FONTICH-DELALLAVE-2005],
        [REF-HARO-ETAL-2016, Chapter 2].

    """
    known_number(tolerance, "tolerance")
    n = len(equilibrium)
    degree = integer_at_least(order, "order", 2)
    program = trace_program(lambda x: tuple(function(x)), n)
    centre = [float(v) for v in equilibrium]
    flat = [float(v) for v in program.jacobian().evaluate(centre)]
    a = [flat[n * i : n * (i + 1)] for i in range(n)]
    values, vectors = eigen_nonsymmetric(a)
    chosen = [
        (v, w)
        for v, w in zip(values, vectors, strict=True)
        if (v.real < 0.0) == stable and v.real != 0.0
    ]
    chosen.sort(key=lambda pair: (-abs(pair[0].real), -pair[0].imag))
    d = len(chosen) if count is None else integer_at_least(count, "count")
    chosen = chosen[:d]
    if d not in (1, 2) or len(chosen) != d:
        raise ContinuationError("the chart needs one or two directions")
    eigenvalues = tuple(v for v, _ in chosen)
    rotating = [turning(v, values) for v in eigenvalues]
    if any(rotating):
        value, vector = chosen[0]
        if d == 1 or abs(eigenvalues[1] - value.conjugate()) > 1e-8 * abs(value):
            raise ContinuationError("a complex pair needs both of its directions")
        columns = [[w.real for w in vector], [-w.imag for w in vector]]
        dynamics = [[value.real, -value.imag], [value.imag, value.real]]
    else:
        columns = [[w.real for w in vector] for _, vector in chosen]
        dynamics = [
            [eigenvalues[i].real if i == j else 0.0 for j in range(d)] for i in range(d)
        ]
    basis = monomial_basis(d, degree)
    table: list[dict[tuple[int, ...], float]] = []
    for i in range(n):
        entries = {(0,) * d: centre[i]}
        for j in range(d):
            entries[_unit(d, j)] = columns[j][i]
        table.append(entries)
    for k in range(2, degree + 1):
        series = tuple(_series(basis, entries) for entries in table)
        forcing = program.evaluate(series)
        found = _homological(a, dynamics, forcing, k, d)
        for i in range(n):
            for alpha, row in found.items():
                table[i][alpha] = row[i]
    size = _radius(table, degree, tolerance)
    return ManifoldChart(
        equilibrium=tuple(centre),
        eigenvalues=eigenvalues,
        dynamics=tuple(map(tuple, dynamics)),
        polynomials=tuple(
            _series(basis, {alpha: c * size ** sum(alpha) for alpha, c in e.items()})
            for e in table
        ),
        program=program,
    )


@_equation("EQ-DYN-MAN-001")
def _radius(
    table: Sequence[Mapping[tuple[int, ...], float]], degree: int, tolerance: float
) -> float:
    """Return the radius in which the neglected terms are small for every state.

    At the radius ``r`` the terms of degree ``k`` have the size ``t_k r^k``. From the
    largest one, of degree ``m`` in the lower half, those in the upper half fall at
    least like ``q^(k-m)``. The first neglected term is estimated by this rate and
    must not exceed ``tolerance`` times the largest term.

    References:
        [EQ-DYN-MAN-001]. The remainder is estimated from the computed terms.

    """
    logs = []
    for entries in table:
        sizes = [0.0] * (degree + 1)
        for alpha, c in entries.items():
            sizes[sum(alpha)] += abs(c)
        logs.append(
            [(k, math.log(v)) for k, v in enumerate(sizes) if k > 0 and v > 0.0]
        )

    @_equation("EQ-DYN-MAN-001")
    def small(log_radius: float) -> bool:
        """Return whether the estimate holds for all states at a radius.

        References:
            [EQ-DYN-MAN-001]. The terms are compared by their logarithms.

        """
        for terms in logs:
            here = [(v + k * log_radius, k) for k, v in terms]
            top, m = max(
                (pair for pair in here if 2 * pair[1] <= degree), default=(0, 0)
            )
            for v, k in here:
                if 2 * k > degree and m > 0:
                    rate = (v - top) / (k - m)
                    if rate * (degree + 1 - m) > math.log(tolerance):
                        return False
        return True

    low, high = -700.0, 700.0
    if small(high) or not small(low):
        return 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if small(middle):
            low = middle
        else:
            high = middle
    return math.exp(low)


@_source("REF-HARO-ETAL-2016", where=None, relation="background")
def _series(
    basis: MonomialBasis, entries: Mapping[tuple[int, ...], float]
) -> TruncatedSeries:
    """Return a truncated series with the given coefficients.

    References:
        [REF-HARO-ETAL-2016]. No mathematical equation is evaluated.

    """
    terms: dict[Sequence[int], float | Fraction] = {
        alpha: value for alpha, value in entries.items()
    }
    return TruncatedSeries(basis, terms)


@_source("REF-HARO-ETAL-2016", where=None, relation="background")
def _unit(dimension: int, j: int) -> tuple[int, ...]:
    """Return the exponent of one variable.

    References:
        [REF-HARO-ETAL-2016]. No mathematical equation is evaluated.

    """
    return tuple(int(i == j) for i in range(dimension))


@_equation("EQ-DYN-MAN-001")
@_source("REF-HARO-ETAL-2016", where="Chapter 2", relation="background")
def _homological(
    a: Sequence[Sequence[float]],
    dynamics: Sequence[Sequence[float]],
    forcing: Sequence[Any],
    k: int,
    d: int,
) -> dict[tuple[int, ...], list[float]]:
    """Return the coefficients of degree ``k`` from those of lower degree.

    The unknowns ``p`` solve ``A p - (Dp) L s = -[f(P)]_k``. The second term maps
    a monomial to monomials of the same degree, so all of them are solved
    together.

    Equation:
        [EQ-DYN-MAN-001].

    References:
        [EQ-DYN-MAN-001], [REF-HARO-ETAL-2016, Chapter 2].

    """
    n = len(a)
    exponents = [(k,)] if d == 1 else [(i, k - i) for i in range(k + 1)]
    place = {alpha: m for m, alpha in enumerate(exponents)}
    size = n * len(exponents)
    rows = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for alpha, m in place.items():
        for i in range(n):
            value = forcing[i]
            rhs[m * n + i] = (
                -float(value.taylor_coefficient(alpha))
                if isinstance(value, TruncatedSeries)
                else 0.0
            )
            for j in range(n):
                rows[m * n + i][m * n + j] += a[i][j]
        # d/ds_j s^alpha times (L s)_j.
        for j in range(d):
            if alpha[j] == 0:
                continue
            for h in range(d):
                if dynamics[j][h] == 0.0:
                    continue
                target = list(alpha)
                target[j] -= 1
                target[h] += 1
                t = place[tuple(target)]
                for i in range(n):
                    rows[t * n + i][m * n + i] -= alpha[j] * dynamics[j][h]
    try:
        solution = _eliminate(rows, rhs)
    except ContinuationError as error:
        raise ContinuationError("the eigenvalues are resonant") from error
    return {alpha: solution[m * n : (m + 1) * n] for alpha, m in place.items()}


@_equation("EQ-DYN-MAN-002")
@_source("REF-KOON-ETAL-2000", where=None, relation="background")
def orbit_manifold_seeds(
    flow: TaylorFlow,
    orbit: PeriodicOrbit,
    *,
    stable: bool,
    count: int = 40,
    distance: float = 1e-6,
    side: int = 1,
) -> tuple[tuple[float, ...], ...]:
    """Return starting points on the manifold of a periodic orbit.

    The eigenvector of the largest (unstable) or smallest (stable) real
    multiplier is carried to ``count`` points of the orbit by the derivative of
    the flow. Integrate the points forward for the unstable and backward for
    the stable manifold.

    Args:
        flow: The recorded system.
        orbit: A periodic orbit with a real multiplier off the unit circle.
        stable: Which manifold.
        count: Number of points along the orbit.
        distance: Distance from the orbit in the norm of the state.
        side: ``1`` or ``-1``, the side of the orbit.

    Returns:
        The states.

    Raises:
        ContinuationError: If there is no such real multiplier.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-MAN-002].

    References:
        [EQ-DYN-MAN-002], [REF-KOON-ETAL-2000].

    """
    if side not in (-1, 1):
        raise ValueError("side must be 1 or -1")
    points = integer_at_least(count, "count")
    away = positive_real(distance, "distance")
    n = flow.dimension
    # The stable direction is the unstable one of the backward flow, whose
    # derivative is large and therefore accurate.
    span = -orbit.period if stable else orbit.period
    run = flow.integrate(
        orbit.state, span, parameters=orbit.parameters, derivative=True, dense=False
    )
    values, vectors = eigen_nonsymmetric(run.derivative or ())
    value, vector = values[0], vectors[0]
    if abs(value.imag) > 1e-9 * abs(value) or abs(value) < 1.0 + 1e-6:
        raise ContinuationError("the orbit has no real multiplier off the unit circle")
    direction = [v.real for v in vector]
    # The points come from the forward solution. A backward run over a whole
    # period would leave a strongly attracting orbit by more than ``distance``.
    ring = flow.integrate(orbit.state, orbit.period, parameters=orbit.parameters)
    seeds = []
    for k in range(points):
        time = orbit.period * k / points
        state = ring(orbit.period - time if stable and k else time)
        size = math.sqrt(math.fsum(map(mul, direction, direction)))
        direction = [v / size for v in direction]
        seeds.append(
            tuple(x + side * away * v for x, v in zip(state, direction, strict=True))
        )
        run = flow.integrate(
            state,
            span / points,
            parameters=orbit.parameters,
            tangents=[[v] for v in direction],
            dense=False,
        )
        direction = [row[0] for row in run.derivative or ()]
        if len(direction) != n:  # pragma: no cover - always requested here
            raise ValueError("the tangent was not integrated")
    return tuple(seeds)
