"""Periodic orbits: finding them, their stability, and families of them.

A periodic orbit is a zero of ``phi(T, x) - x`` with the flow ``phi`` and an
unknown period. Newton's method uses the derivative of the flow from the Taylor
integrator. The point on the orbit is free, and in a conservative system the
orbit is one of a family, so the correction of least norm is taken
([EQ-DYN-ORB-001]). A strongly unstable orbit is divided into segments, whose
end points are all unknowns.

The eigenvalues of the derivative over one period, the Floquet multipliers,
decide the stability ([EQ-DYN-ORB-002]). :func:`continue_periodic_orbits` follows
an orbit in dependence on a parameter and locates folds, period doublings and
the birth of tori from them. A reversible system has symmetric orbits that are
found from one half; :func:`continue_symmetric_orbits` follows their families,
for example those of the restricted three-body problem ([EQ-DYN-ORB-003]).

Main entry points:
    ``find_periodic_orbit``, ``PeriodicOrbit``.
    ``orbit_from_hopf``: the first orbit after a Hopf bifurcation.
    ``continue_periodic_orbits``: a branch in a parameter.
    ``find_symmetric_orbit``, ``continue_symmetric_orbits``: orbits that are
        mapped to themselves by a reflection with reversed time.

Assumptions:
    The equation has no explicit time.

Common pitfalls:
    - A guess of the period near a multiple of the period converges to an orbit
      that is run through several times.
    - The multipliers of a very unstable orbit lose digits: an error of the
      derivative of ``1e-14`` relative to its largest entry is all that the
      smallest multipliers have.

References:
    [EQ-DYN-ORB-001], [EQ-DYN-ORB-002], [EQ-DYN-ORB-003],
    [REF-KUZNETSOV-2004], [REF-HOWELL-PERNICKA-1993], [REF-KOON-ETAL-2000].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.continuation import (
    ContinuationError,
    CurvePoint,
    _eliminate,
    trace_curve,
)
from uncertis.dynamics.equilibria import Bifurcation
from uncertis.numerics.linalg import (
    eigen_nonsymmetric,
    singular_value_decomposition,
)
from uncertis.numerics.linalg.nonsymmetric import typical_sizes
from uncertis.numerics.ode.taylor_series import TaylorFlow, TaylorSolution

__all__ = [
    "OrbitBifurcation",
    "OrbitFamily",
    "PeriodicOrbit",
    "continue_periodic_orbits",
    "continue_symmetric_orbits",
    "find_periodic_orbit",
    "find_symmetric_orbit",
    "orbit_from_hopf",
]

Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class PeriodicOrbit:
    """A periodic orbit with its Floquet multipliers.

    Attributes:
        state: A point of the orbit.
        period: The period.
        monodromy: Derivative of the flow over one period at ``state``.
        multipliers: Its eigenvalues by decreasing modulus.
        closure: Largest component of ``phi(T, x) - x``.
        parameters: Values of the parameters of the system.

    References:
        [EQ-DYN-ORB-001], [EQ-DYN-ORB-002], [REF-KUZNETSOV-2004].

    """

    state: tuple[float, ...]
    period: float
    monodromy: Matrix
    multipliers: tuple[complex, ...]
    closure: float
    parameters: tuple[float, ...] = ()

    @property
    @_equation("EQ-DYN-ORB-002")
    def nontrivial(self) -> tuple[complex, ...]:
        """Return the multipliers without the one that belongs to the orbit.

        The multiplier nearest to one is left out.

        References:
            [EQ-DYN-ORB-002]. The velocity is an eigenvector with the value one.

        """
        values = self.multipliers
        k = min(range(len(values)), key=lambda i: abs(values[i] - 1.0))
        return values[:k] + values[k + 1 :]

    @property
    @_equation("EQ-DYN-ORB-002")
    def stable(self) -> bool:
        """Return whether neighbouring solutions approach the orbit.

        References:
            [EQ-DYN-ORB-002]. All other multipliers are inside the unit circle.

        """
        return all(abs(v) < 1.0 for v in self.nontrivial)

    @property
    @_equation("EQ-DYN-ORB-002")
    def exponents(self) -> tuple[float, ...]:
        """Return the growth rates ``log |mu| / T`` of the multipliers.

        References:
            [EQ-DYN-ORB-002]. The Floquet exponents are evaluated.

        """
        return tuple(
            math.log(abs(v)) / self.period if v else -math.inf for v in self.multipliers
        )

    @property
    @_equation("EQ-DYN-ORB-002")
    def stability_indices(self) -> tuple[float, ...]:
        """Return ``(mu + 1/mu)/2`` for each pair of a conservative orbit.

        The multipliers of a conservative or reversible system come in pairs
        ``mu, 1/mu``. The pair nearest to one is left out. An index between -1
        and 1 belongs to a stable pair. Four complex multipliers off the unit
        circle have no real index; ``nan`` is returned for them.

        References:
            [EQ-DYN-ORB-002]. The indices are the roots of the reduced
            characteristic polynomial, found from traces of powers.

        """
        n = len(self.monodromy)
        if n % 2:
            raise ValueError("stability indices need an even number of states")
        # The sums mu + 1/mu follow from the traces of M and of M^2, which are
        # accurate also when the multipliers near one are not.
        trace = math.fsum(self.monodromy[i][i] for i in range(n))
        if n == 2:
            return (0.5 * trace,)
        square = math.fsum(
            self.monodromy[i][j] * self.monodromy[j][i]
            for i in range(n)
            for j in range(n)
        )
        if n == 4:
            return (0.5 * (trace - 2.0),)
        if n != 6:
            raise ValueError("stability indices are defined for up to six states")
        # s_1 + s_2 = tr M - 2, s_1^2 + s_2^2 = tr M^2 + 4 - 2.
        total = trace - 2.0
        squares = square + 2.0
        root = 2.0 * squares - total * total
        if root < -1e-9 * max(1.0, abs(squares)):
            return (math.nan, math.nan)
        half = 0.5 * math.sqrt(max(root, 0.0))
        return (0.5 * (0.5 * total + half), 0.5 * (0.5 * total - half))


@_equation("EQ-DYN-ORB-002")
def _orbit(
    state: Sequence[float],
    period: float,
    monodromy: Matrix,
    closure: float,
    parameters: Sequence[float] = (),
) -> PeriodicOrbit:
    """Return an orbit with the eigenvalues of its monodromy matrix.

    References:
        [EQ-DYN-ORB-002]. The multipliers are computed.

    """
    return PeriodicOrbit(
        state=tuple(state),
        period=period,
        monodromy=monodromy,
        multipliers=eigen_nonsymmetric(monodromy)[0],
        closure=closure,
        parameters=tuple(parameters),
    )


@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def _largest_values(runs: Sequence[TaylorSolution]) -> list[float]:
    """Return the largest magnitude of every state at the ends of the steps.

    References:
        [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

    """
    states = [run.final for run in runs]
    states += [tuple(c[0] for c in piece) for run in runs for piece in run.coefficients]
    return [max(map(abs, values)) for values in zip(*states, strict=True)]


@_equation("EQ-DYN-ORB-001")
def _sizes(
    runs: Sequence[TaylorSolution], first: Sequence[float], derivative: Matrix
) -> list[float]:
    """Return the size by which the changes of every state are measured.

    It is the largest value along the runs. A thousandth of the value for the first
    guess is a lower limit, so that a state can tend to zero.

    References:
        [EQ-DYN-ORB-001]. The unknowns are made dimensionless.

    """
    largest = _largest_values(runs)
    return typical_sizes(
        [max(a, 1e-3 * b) for a, b in zip(largest, first, strict=True)], derivative
    )


@_equation("EQ-DYN-ORB-001")
@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def find_periodic_orbit(
    flow: TaylorFlow,
    state: Sequence[float],
    period: float,
    *,
    parameters: Sequence[float] = (),
    segments: int | None = None,
    fixed_period: bool = False,
    tolerance: float = 1e-12,
    max_iterations: int = 40,
) -> PeriodicOrbit:
    """Return the periodic orbit near a guess.

    Args:
        flow: The recorded system, without explicit time.
        state: Approximate point of the orbit.
        period: Approximate period.
        parameters: Values of the parameters.
        segments: Number of pieces of the orbit. More pieces enlarge the region
            of convergence for unstable orbits. By default the orbit is one piece,
            and four are tried if that does not converge.
        fixed_period: Keep the period, for a conservative system.
        tolerance: Size of the last correction of every state relative to its
            largest value on the orbit, and of the period relative to itself.
        max_iterations: Largest number of iterations.

    Returns:
        The orbit with its multipliers.

    Raises:
        ContinuationError: If the iteration does not converge.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-ORB-001].

    References:
        [EQ-DYN-ORB-001], [REF-KUZNETSOV-2004].

    """
    settings = (parameters, fixed_period, tolerance, max_iterations)
    if segments is not None:
        return _newton_orbit(flow, state, period, segments, *settings)
    try:
        return _newton_orbit(flow, state, period, 1, *settings)
    except ContinuationError:
        return _newton_orbit(flow, state, period, 4, *settings)


@_equation("EQ-DYN-ORB-001")
@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def _newton_orbit(
    flow: TaylorFlow,
    state: Sequence[float],
    period: float,
    segments: int,
    parameters: Sequence[float],
    fixed_period: bool,
    tolerance: float,
    max_iterations: int,
) -> PeriodicOrbit:
    """Return the periodic orbit near a guess with a given number of pieces.

    Raises:
        ContinuationError: If the iteration does not converge.

    Equation:
        [EQ-DYN-ORB-001].

    References:
        [EQ-DYN-ORB-001], [REF-KUZNETSOV-2004]. Newton's method with steps of least
        norm.

    """
    n = flow.dimension
    count = integer_at_least(segments, "segments")
    length = positive_real(period, "period")
    nodes = [[float(v) for v in state]]
    for _ in range(count - 1):
        run = flow.integrate(
            nodes[-1], length / count, parameters=parameters, dense=False
        )
        nodes.append(list(run.final))
    width = count * n + (0 if fixed_period else 1)
    first: list[float] = []
    smallest = math.inf
    for _ in range(integer_at_least(max_iterations, "max_iterations")):
        runs = [
            flow.integrate(
                node, length / count, parameters=parameters, derivative=True
            )
            for node in nodes
        ]
        monodromy = _chain(runs, n)
        first = first or _largest_values(runs)
        sizes = _sizes(runs, first, monodromy)
        rows = []
        residual = []
        closure = level = 0.0
        for k, run in enumerate(runs):
            after = (k + 1) % count
            slope = flow.rhs(0.0, run.final, parameters)
            for i, size in enumerate(sizes):
                row = [0.0] * width
                for j, other in enumerate(sizes):
                    row[k * n + j] += _entry(run, i, j) * other / size
                rounding = 1.0 + math.fsum(map(abs, row))
                row[after * n + i] -= 1.0
                if not fixed_period:
                    row[-1] = slope[i] * length / (count * size)
                gap = run.final[i] - nodes[after][i]
                closure = max(closure, abs(gap))
                level = max(level, abs(gap) / (size * rounding))
                rows.append(tuple(row))
                residual.append(gap / size)
        move = _least_norm(rows, residual)
        change = max(map(abs, move))
        if change <= tolerance or smallest <= level < 1e-12:
            speed = flow.rhs(0.0, nodes[0], parameters)
            if all(
                abs(v) * length <= 1e-7 * a for v, a in zip(speed, sizes, strict=True)
            ):
                raise ContinuationError(
                    "the iteration went to an equilibrium; start farther from it"
                )
            return _orbit(nodes[0], length, monodromy, closure, parameters)
        smallest = min(smallest, level)
        # A long step is shortened; near the solution the full step is taken.
        factor = min(1.0, 0.5 / change)
        nodes = [
            [v - factor * move[k * n + i] * sizes[i] for i, v in enumerate(node)]
            for k, node in enumerate(nodes)
        ]
        if not fixed_period:
            length *= 1.0 - factor * move[-1]
    raise ContinuationError("no periodic orbit was found near the guess")


@_equation("EQ-DYN-ORB-001")
@_equation("EQ-DYN-NF-002")
@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def orbit_from_hopf(
    flow: TaylorFlow,
    hopf: Bifurcation,
    amplitude: float,
    *,
    parameters: Sequence[float] = (0.0,),
    parameter: int = 0,
    max_iterations: int = 40,
) -> PeriodicOrbit:
    """Return a small periodic orbit that was born at a Hopf point.

    The size of the orbit is prescribed and the parameter is an unknown, so it
    does not matter on which side of the bifurcation the orbits exist, and the
    equilibrium is excluded.

    Args:
        flow: The recorded system with parameters.
        hopf: The bifurcation from
            :func:`~uncertis.dynamics.continue_equilibria`.
        amplitude: Distance from the equilibrium along the critical
            eigenvector.
        parameters: Values of all parameters; that of the bifurcation parameter
            is replaced.
        parameter: Position of the bifurcation parameter.
        max_iterations: Largest number of iterations.

    Returns:
        The orbit; its parameters contain the value that was found.

    Raises:
        ContinuationError: If the iteration does not converge.
        ValueError: If the bifurcation is not a Hopf point.

    Equation:
        [EQ-DYN-ORB-001], [EQ-DYN-NF-002].

    References:
        [EQ-DYN-ORB-001], [EQ-DYN-NF-002], [REF-KUZNETSOV-2004].

    """
    n = flow.dimension
    state, period = hopf.periodic_guess(positive_real(amplitude, "amplitude"))
    centre = hopf.equilibrium.state
    vector = hopf.vector or ()
    first = [v.real for v in vector]
    second = [v.imag for v in vector]
    size = math.sqrt(math.fsum(map(mul, first, first)))
    first = [v / size for v in first]
    reach = [
        amplitude * max(abs(v), abs(w)) for v, w in zip(first, second, strict=True)
    ]
    values = list(parameters)
    u = [*state, period, hopf.equilibrium.parameter]
    for _ in range(max_iterations):
        values[parameter] = u[n + 1]
        run = flow.integrate(
            u[:n], u[n], parameters=values, derivative=True, dense=False
        )
        slope = flow.rhs(0.0, run.final, values)
        by_parameter = [row[parameter] for row in run.parameter_derivative or ()]
        # The unknowns are measured by the size of the orbit, the period and the
        # change of the parameter that moves the end of the orbit by its size.
        sizes = typical_sizes(reach, run.derivative or ())
        pull = max(abs(b) / a for a, b in zip(sizes, by_parameter, strict=True))
        units = [*sizes, u[n], 1.0 / pull if pull > 0.0 else 1.0]
        rows = [
            [*(_entry(run, i, j) - float(i == j) for j in range(n)), slope[i], b]
            for i, b in enumerate(by_parameter)
        ]
        away = [a - b for a, b in zip(u, centre, strict=False)]
        rows += [[*first, 0.0, 0.0], [*second, 0.0, 0.0]]
        residual = [
            *(a - b for a, b in zip(run.final, u, strict=False)),
            math.fsum(map(mul, first, away)) - amplitude,
            math.fsum(map(mul, second, away))
            - amplitude * math.fsum(map(mul, second, first)),
        ]
        move = _eliminate([list(map(mul, row, units)) for row in rows], residual)
        u = [a - d * b for a, d, b in zip(u, move, units, strict=True)]
        if not u[n] > 0.0:
            break
        if all(
            abs(d) * b <= 1e-11 * max(b, abs(a))
            for a, d, b in zip(u, move, units, strict=True)
        ):
            values[parameter] = u[n + 1]
            return find_periodic_orbit(flow, u[:n], u[n], parameters=values)
    raise ContinuationError("no periodic orbit was found near the Hopf point")


@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def _entry(run: TaylorSolution, i: int, j: int) -> float:
    """Return an entry of the derivative of a run.

    References:
        [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

    """
    if run.derivative is None:  # pragma: no cover - always requested here
        raise ValueError("the derivative was not integrated")
    return run.derivative[i][j]


@_equation("EQ-DYN-ORB-001")
def _least_norm(rows: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Return the shortest solution of a linear system in the sense of least squares.

    Singular values below ``1e-9`` of the largest are taken as zero: the free
    phase and the members of a family give such values.

    References:
        [EQ-DYN-ORB-001]. The pseudo-inverse is applied.

    """
    split = singular_value_decomposition(tuple(map(tuple, rows)))
    top = split.singular_values[0]
    move = [0.0] * len(rows[0])
    for k, sigma in enumerate(split.singular_values):
        if sigma <= 1e-9 * top:
            break
        along = math.fsum(u[k] * b for u, b in zip(split.u, rhs, strict=True)) / sigma
        for i, row in enumerate(split.v):
            move[i] += along * row[k]
    return move


@_equation("EQ-DYN-ORB-002")
def _chain(runs: Sequence[TaylorSolution], n: int) -> Matrix:
    """Return the product of the derivatives of all segments.

    References:
        [EQ-DYN-ORB-002]. The chain rule is applied.

    """
    total = [[float(i == j) for j in range(n)] for i in range(n)]
    for run in runs:
        columns = list(zip(*total, strict=True))
        total = [
            [math.fsum(map(mul, row, column)) for column in columns]
            for row in run.derivative or ()
        ]
    return tuple(map(tuple, total))


@dataclass(frozen=True, slots=True)
class OrbitBifurcation:
    """A special orbit of a family.

    Attributes:
        kind: ``"fold"``, ``"period_doubling"``, ``"torus"``, ``"branch"``, or
            ``"stability"`` for a symmetric orbit with an index of one.
        orbit: The orbit there.
        vector: Real critical direction at a period doubling.
        other_direction: At a branch point the direction of the second family
            in the unknowns of the continuation.

    References:
        [EQ-DYN-ORB-002], [REF-KUZNETSOV-2004].

    """

    kind: str
    orbit: PeriodicOrbit
    vector: tuple[float, ...] | None = None
    other_direction: tuple[float, ...] | None = None

    @_equation("EQ-DYN-ORB-002")
    def doubled_guess(self, distance: float) -> tuple[tuple[float, ...], float]:
        """Return a state and a period near the orbit with twice the period.

        Args:
            distance: Distance from the orbit along the critical direction.

        Raises:
            ValueError: If this is not a period doubling.

        References:
            [EQ-DYN-ORB-002]. The critical direction is added.

        """
        if self.kind != "period_doubling" or self.vector is None:
            raise ValueError("only a period doubling has an orbit of twice the period")
        state = tuple(
            x + distance * v for x, v in zip(self.orbit.state, self.vector, strict=True)
        )
        return state, 2.0 * self.orbit.period


@dataclass(frozen=True, slots=True)
class OrbitFamily:
    """A family of periodic orbits.

    Attributes:
        orbits: The orbits in order.
        bifurcations: The special orbits in the same order.
        message: Why the tracing ended.

    References:
        [EQ-DYN-ORB-001], [REF-KUZNETSOV-2004].

    """

    orbits: tuple[PeriodicOrbit, ...]
    bifurcations: tuple[OrbitBifurcation, ...]
    message: str


@_equation("EQ-DYN-ORB-002")
def _doubling_test(orbit: PeriodicOrbit) -> float:
    """Return ``det(M + I)`` without the trivial multiplier, scaled.

    References:
        [EQ-DYN-ORB-002]. It vanishes at a multiplier of -1.

    """
    product = 1.0 + 0j
    for v in orbit.nontrivial:
        product *= (v + 1.0) / max(1.0, abs(v))
    return product.real


@_equation("EQ-DYN-ORB-002")
def _torus_test(orbit: PeriodicOrbit) -> float:
    """Return the product of ``mu_i mu_j - 1`` over the pairs, scaled.

    References:
        [EQ-DYN-ORB-002]. It vanishes for a conjugate pair on the unit circle.

    """
    values = orbit.nontrivial
    product = 1.0 + 0j
    for i, a in enumerate(values):
        for b in values[:i]:
            product *= (a * b - 1.0) / max(1.0, abs(a * b))
    return product.real


@_equation("EQ-DYN-ORB-001")
@_equation("EQ-DYN-CONT-001")
@_source("REF-KUZNETSOV-2004", where=None, relation="background")
def continue_periodic_orbits(
    flow: TaylorFlow,
    orbit: PeriodicOrbit,
    *,
    parameter: int = 0,
    parameter_range: tuple[float, float],
    direction: float = 1.0,
    step: float = 0.05,
    max_step: float = 0.5,
    max_points: int = 200,
    scale: Sequence[float] | None = None,
    stop: Callable[[PeriodicOrbit], bool] | None = None,
) -> OrbitFamily:
    """Follow a periodic orbit in dependence on a parameter.

    Args:
        flow: The recorded system with parameters, without explicit time.
        orbit: An orbit of the family with its parameters.
        parameter: Position of the parameter that varies.
        parameter_range: The tracing ends outside of this interval.
        direction: ``1`` starts toward larger parameters, ``-1`` toward smaller
            ones.
        step: First step of the arc length in state, period and parameter.
        max_step: Largest step.
        max_points: Largest number of orbits.
        scale: Typical sizes of the states, the period and the parameter.
        stop: The tracing ends at the first orbit where it is true.

    Returns:
        The orbits and the located bifurcations.

    Raises:
        ContinuationError: If the family cannot be entered.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-ORB-001], [EQ-DYN-CONT-001].

    References:
        [EQ-DYN-ORB-001], [EQ-DYN-CONT-001], [REF-KUZNETSOV-2004].

    """
    n = flow.dimension
    if not 0 <= parameter < flow.parameters:
        raise ValueError("the flow has no such parameter")
    low, high = parameter_range
    fixed = list(orbit.parameters)
    anchor = list(orbit.state)
    known: dict[tuple[float, ...], PeriodicOrbit] = {}

    @_source("REF-KUZNETSOV-2004", where=None, relation="background")
    def constants(u: Sequence[float]) -> list[float]:
        """Return the parameters for the unknowns ``u``.

        References:
            [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

        """
        return [u[n + 1] if i == parameter else v for i, v in enumerate(fixed)]

    @_equation("EQ-DYN-ORB-001")
    def problem(u: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return closing and phase conditions with their derivatives.

        References:
            [EQ-DYN-ORB-001]. One integration with derivatives is made.

        """
        values = constants(u)
        if not u[n] > 0.0:
            raise ContinuationError("the period became negative")
        run = flow.integrate(
            u[:n], u[n], parameters=values, derivative=True, dense=False
        )
        slope = flow.rhs(0.0, run.final, values)
        known[tuple(u)] = _orbit(
            u[:n],
            u[n],
            run.derivative or (),
            max(abs(a - b) for a, b in zip(run.final, u, strict=False)),
            values,
        )
        rows = []
        for i in range(n):
            row = [_entry(run, i, j) - float(i == j) for j in range(n)]
            by_parameter = (run.parameter_derivative or ())[i][parameter]
            rows.append([*row, slope[i], by_parameter])
        velocity = flow.rhs(0.0, anchor, values)
        size = math.sqrt(math.fsum(map(mul, velocity, velocity))) or 1.0
        rows.append([*(v / size for v in velocity), 0.0, 0.0])
        phase = math.fsum(
            v * (a - b) for v, a, b in zip(velocity, u, anchor, strict=False)
        )
        return (
            [*(a - b for a, b in zip(run.final, u, strict=False)), phase / size],
            rows,
        )

    @_source("REF-KUZNETSOV-2004", where=None, relation="background")
    def at(point: CurvePoint) -> PeriodicOrbit:
        """Return the orbit of a point of the curve.

        References:
            [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

        """
        if point.point not in known:
            problem(point.point)
        return known[point.point]

    @_source("REF-KUZNETSOV-2004", where=None, relation="background")
    def keep(point: CurvePoint) -> None:
        """Move the phase condition to the newest orbit.

        References:
            [REF-KUZNETSOV-2004]. No mathematical equation is evaluated.

        """
        anchor[:] = point.point[:n]
        here = at(point)
        known.clear()
        known[point.point] = here
        family.append(here)

    family: list[PeriodicOrbit] = []
    curve = trace_curve(
        problem,
        [*orbit.state, orbit.period, orbit.parameters[parameter]],
        direction=[0.0] * (n + 1) + [float(direction)],
        step=step,
        max_step=max_step,
        max_points=max_points,
        scale=scale,
        accepted=keep,
        stop=lambda p: (
            not low <= p.point[n + 1] <= high or (stop is not None and stop(at(p)))
        ),
        tests={
            "fold": lambda p: p.tangent[n + 1],
            "period_doubling": lambda p: _doubling_test(at(p)),
            "torus": lambda p: _torus_test(at(p)),
        },
        tolerance=1e-10,
    )
    found = []
    for event in curve.events:
        problem(event.location.point)
        here = known[event.location.point]
        vector = None
        if event.kind == "torus" and not _on_circle(here):
            continue
        if event.kind == "period_doubling":
            values, vectors = eigen_nonsymmetric(here.monodromy)
            k = min(range(n), key=lambda i: abs(values[i] + 1.0))
            vector = tuple(v.real for v in vectors[k])
        found.append(OrbitBifurcation(event.kind, here, vector, event.other_direction))
    return OrbitFamily(tuple(family), tuple(found), curve.message)


@_equation("EQ-DYN-ORB-002")
def _on_circle(orbit: PeriodicOrbit) -> bool:
    """Return whether the critical pair of a torus test is complex.

    References:
        [EQ-DYN-ORB-002]. A real pair ``mu, 1/mu`` gives the same test value.

    """
    values = orbit.nontrivial
    pairs = [(a, b) for i, a in enumerate(values) for b in values[:i]]
    a, _ = min(pairs, key=lambda pair: abs(pair[0] * pair[1] - 1.0))
    return abs(a.imag) > 1e-6


@_equation("EQ-DYN-ORB-003")
def _reflected(half: Matrix, signs: Sequence[int]) -> Matrix:
    """Return the monodromy matrix ``R M^-1 R M`` from half a period.

    References:
        [EQ-DYN-ORB-003]. The second half is the reflected first one.

    """
    n = len(half)
    columns = []
    for j in range(n):
        x = _eliminate(half, [signs[i] * half[i][j] for i in range(n)])
        columns.append([signs[i] * v for i, v in enumerate(x)])
    return tuple(zip(*columns, strict=True))


class _HalfOrbit:
    """The equations of a symmetric orbit in its free components.

    References:
        [EQ-DYN-ORB-003].

    """

    @_source("REF-HOWELL-PERNICKA-1993", where=None, relation="background")
    def __init__(
        self, flow: TaylorFlow, signs: Sequence[int], parameters: Sequence[float]
    ) -> None:
        """Split the states by the sign of the reflection.

        Raises:
            ValueError: If the reflection does not have the right shape.

        References:
            [REF-HOWELL-PERNICKA-1993]. No mathematical equation is evaluated.

        """
        if len(signs) != flow.dimension or any(s not in (-1, 1) for s in signs):
            raise ValueError("signs needs +1 or -1 for every state")
        self.flow, self.signs = flow, tuple(signs)
        self.parameters = tuple(parameters)
        self.free = [i for i, s in enumerate(signs) if s == 1]
        self.vanish = [i for i, s in enumerate(signs) if s == -1]

    @_source("REF-HOWELL-PERNICKA-1993", where=None, relation="background")
    def state(self, u: Sequence[float]) -> list[float]:
        """Return the initial state on the fixed set of the reflection.

        References:
            [REF-HOWELL-PERNICKA-1993]. No mathematical equation is evaluated.

        """
        full = [0.0] * len(self.signs)
        for i, v in zip(self.free, u, strict=False):
            full[i] = v
        return full

    @_equation("EQ-DYN-ORB-003")
    def problem(self, u: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return the components that must vanish after half a period.

        References:
            [EQ-DYN-ORB-003]. One integration with derivatives is made.

        """
        run = self.run(u, dense=False)
        return self.conditions(run)

    @_equation("EQ-DYN-ORB-003")
    def run(self, u: Sequence[float], *, dense: bool) -> TaylorSolution:
        """Integrate over half a period with the derivatives.

        Raises:
            ContinuationError: If the half period is not positive.

        References:
            [EQ-DYN-ORB-003]. The motion starts on the fixed set.

        """
        if not u[-1] > 0.0:
            raise ContinuationError("the period became negative")
        return self.flow.integrate(
            self.state(u),
            u[-1],
            parameters=self.parameters,
            derivative=True,
            dense=dense,
        )

    @_equation("EQ-DYN-ORB-003")
    def conditions(self, run: TaylorSolution) -> tuple[list[float], list[list[float]]]:
        """Return the final components that must vanish and their derivatives.

        References:
            [EQ-DYN-ORB-003]. The rows belong to the free components and the time.

        """
        slope = self.flow.rhs(0.0, run.final, self.parameters)
        return (
            [run.final[i] for i in self.vanish],
            [
                [*(_entry(run, i, j) for j in self.free), slope[i]]
                for i in self.vanish
            ],
        )

    @_equation("EQ-DYN-ORB-003")
    def orbit(self, u: Sequence[float]) -> PeriodicOrbit:
        """Return the full orbit for the unknowns.

        References:
            [EQ-DYN-ORB-003]. The second half is the reflection of the first.

        """
        start = self.state(u)
        run = self.flow.integrate(
            start, u[-1], parameters=self.parameters, derivative=True, dense=False
        )
        monodromy = _reflected(run.derivative or (), self.signs)
        gap = max(abs(run.final[i]) for i in self.vanish)
        return _orbit(start, 2.0 * u[-1], monodromy, gap, self.parameters)


@_equation("EQ-DYN-ORB-003")
@_source("REF-HOWELL-PERNICKA-1993", where=None, relation="background")
def find_symmetric_orbit(
    flow: TaylorFlow,
    state: Sequence[float],
    half_period: float,
    signs: Sequence[int],
    *,
    fixed: int,
    parameters: Sequence[float] = (),
    tolerance: float = 1e-13,
    max_iterations: int = 40,
) -> PeriodicOrbit:
    """Return a symmetric periodic orbit of a reversible system.

    If ``t -> -t`` together with a change of sign of some states maps solutions
    to solutions, an orbit that meets the set where these states vanish at two
    times is periodic with twice the time between.

    Args:
        flow: The recorded system.
        state: Approximate initial state; the reflected components are taken as
            zero.
        half_period: Approximate time to the second crossing.
        signs: ``-1`` for every state that changes its sign, ``1`` otherwise.
        fixed: Position of the component that is kept; it selects the member
            of the family.
        parameters: Values of the parameters.
        tolerance: Size of the last correction of every state relative to its
            largest value on the orbit, and of the time relative to itself.
        max_iterations: Largest number of iterations.

    Returns:
        The orbit with its multipliers.

    Raises:
        ContinuationError: If the iteration does not converge.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-ORB-003].

    References:
        [EQ-DYN-ORB-003], [REF-HOWELL-PERNICKA-1993].

    """
    finite_entries(state, "state")
    half = _HalfOrbit(flow, signs, parameters)
    if fixed not in half.free:
        raise ValueError("fixed must be a component that keeps its sign")
    if len(half.free) != len(half.vanish):
        raise ValueError("the reflection must fix half of the states")
    time = positive_real(half_period, "half_period")
    u = [*(float(state[i]) for i in half.free), time]
    held = half.free.index(fixed)
    first: list[float] = []
    previous = math.inf
    for _ in range(integer_at_least(max_iterations, "max_iterations")):
        run = half.run(u, dense=True)
        first = first or _largest_values([run])
        sizes = _sizes([run], first, run.derivative or ())
        units = [*(sizes[i] for i in half.free), u[-1]]
        residual, rows = half.conditions(run)
        own = [sizes[i] for i in half.vanish]
        scaled = [
            [v * unit / size for v, unit in zip(row, units, strict=True)]
            for row, size in zip(rows, own, strict=True)
        ]
        selector = [float(j == held) for j in range(len(u))]
        move = _eliminate(
            [*scaled, selector],
            [*(v / size for v, size in zip(residual, own, strict=True)), 0.0],
        )
        change = max(map(abs, move))
        factor = min(1.0, 0.2 / change) if change else 1.0
        u = [a - factor * d * b for a, d, b in zip(u, move, units, strict=True)]
        if change <= tolerance or 0.5 * previous <= change <= 1e-9:
            return half.orbit(u)
        previous = change
    raise ContinuationError("no symmetric orbit was found near the guess")


@_equation("EQ-DYN-ORB-003")
@_equation("EQ-DYN-CONT-001")
@_source("REF-HOWELL-PERNICKA-1993", where=None, relation="background")
def continue_symmetric_orbits(
    flow: TaylorFlow,
    orbit: PeriodicOrbit,
    signs: Sequence[int],
    *,
    direction: Sequence[float],
    step: float = 0.01,
    max_step: float = 0.05,
    max_points: int = 100,
    stop: Callable[[PeriodicOrbit], bool] | None = None,
    scale: Sequence[float] | None = None,
) -> OrbitFamily:
    """Follow a family of symmetric periodic orbits.

    The unknowns are the components that keep their sign, in their order, and
    half of the period. A branch point is an orbit at which another symmetric
    family begins, such as the halo orbits at the planar Lyapunov orbits.

    Args:
        flow: The recorded system.
        orbit: A member of the family.
        signs: As in :func:`find_symmetric_orbit`.
        direction: First direction in the unknowns, for example the
            ``other_direction`` of a branch point.
        step: First step of the arc length.
        max_step: Largest step.
        max_points: Largest number of orbits.
        stop: The tracing ends at the first orbit where it is true.
        scale: Typical sizes of the unknowns.

    Returns:
        The orbits, with branch points and changes of stability.

    Raises:
        ContinuationError: If the family cannot be entered.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-ORB-003], [EQ-DYN-CONT-001].

    References:
        [EQ-DYN-ORB-003], [EQ-DYN-CONT-001], [REF-HOWELL-PERNICKA-1993].

    """
    half = _HalfOrbit(flow, signs, orbit.parameters)
    start = [*(orbit.state[i] for i in half.free), 0.5 * orbit.period]
    family: list[PeriodicOrbit] = []
    curve = trace_curve(
        half.problem,
        start,
        direction=direction,
        step=step,
        max_step=max_step,
        max_points=max_points,
        scale=scale,
        accepted=lambda p: family.append(half.orbit(p.point)),
        stop=lambda p: stop is not None and stop(family[-1]),
        tolerance=1e-11,
    )
    found = [
        OrbitBifurcation(
            e.kind, half.orbit(e.location.point), None, e.other_direction
        )
        for e in curve.events
    ]
    return OrbitFamily(tuple(family), tuple(found), curve.message)
