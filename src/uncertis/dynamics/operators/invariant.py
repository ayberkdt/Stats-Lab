"""The long-time law of an expanding map, with proofs.

A map with slopes larger than one spreads every density, and after many steps nearly all
starting points show the same histogram: the invariant density ``f = L f``. A histogram
of a long computed orbit is no proof of it; rounding can even end the orbit in a short
cycle.

Here ``f`` is enclosed in four steps, all with interval arithmetic:

1. constants of ``Var(L f) <= kappa Var(f) + B |f|_1`` from the slopes
   ([EQ-OPER-ULAM-001]);
2. the matrix of Ulam for a coarse grid, and how fast its powers shrink densities with
sum
   zero ([EQ-OPER-ULAM-002]);
3. from both, a bound of ``(1 - L)^(-1)`` on functions with mean zero
   ([EQ-OPER-ULAM-003]);
4. an approximate density ``g`` and bounds of what is left over, ``L g - g``
   ([EQ-OPER-ULAM-004]).

``g`` is a polynomial if every branch covers the whole interval. Otherwise the density
jumps, and ``g`` is a polynomial on each piece between the computed jumps. The errors
are near the rounding errors. Step functions on equal cells, the method of Ulam itself,
are there for comparison. Mean values over long orbits, the exponent of Lyapunov and the
variance of time averages follow with bounds ([EQ-OPER-ULAM-005], [EQ-OPER-ULAM-006]).

Main entry points:
    ``invariant_density``: the density with bounds.
    ``InvariantDensity``: probabilities, mean values, the exponent of Lyapunov, the
        variance of time averages, and how fast the map mixes.

Assumptions:
    Those of :class:`~uncertis.dynamics.operators.ExpandingMap`. The statements are
    about the exact map and almost all starting points, not about orbits in floats.

Common pitfalls:
    - If a branch does not cover the interval, the density has jumps. Ask for
      probabilities then: the enclosure of the value at a point is wide, because the
      point may lie on either side of a jump.
    - With step functions the error falls like one over the number of cells, and the
      enclosure of the variance of time averages is wide.

References:
    [EQ-OPER-ULAM-001], [EQ-OPER-ULAM-002], [EQ-OPER-ULAM-003], [EQ-OPER-ULAM-004],
    [EQ-OPER-ULAM-005], [EQ-OPER-ULAM-006], [REF-LASOTA-YORKE-1973], [REF-LI-1976],
    [REF-GALATOLO-NISOLI-2014], [REF-GALATOLO-ETAL-2023], [REF-WORMELL-2019].

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.operators._pieces import Pieces
from uncertis.dynamics.operators._transfer import Polynomials, Steps, memory_of
from uncertis.dynamics.operators.expanding import (
    Branch,
    ExpandingMap,
    Number,
    interval_of,
    value_on,
)
from uncertis.numerics import admath
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.verified import Interval
from uncertis.numerics.verified.interval import enclose_constant

__all__ = ["InvariantDensity", "invariant_density"]

Function = Callable[[Any], Any]

_SIGNED = Interval(-1.0, 1.0)


class InvariantDensity:
    """The invariant density of an expanding map, enclosed.

    An approximation ``g`` and a proved bound of ``|f - g|_1`` stand for the density
    ``f``.

    Attributes:
        system: The map.
        error: Proved bound of the integral of ``|f - g|``.
        variation_error: Proved bound of the variation of ``f - g``, and with it of
            ``|f(x) - g(x)|`` at every point. It is of order one if the density has
            jumps, because the places of the jumps are known only up to rounding.
        mixing_steps: Number of steps ``N`` after which functions with mean zero have
            shrunk by ``mixing_factor`` in a norm made of size and variation.
        mixing_factor: The factor, below one.

    References:
        [EQ-OPER-ULAM-003], [EQ-OPER-ULAM-004].

    """

    __slots__ = (
        "_basis",
        "_memory",
        "_slack",
        "_values",
        "error",
        "mixing_factor",
        "mixing_steps",
        "system",
        "variation_error",
    )

    @_equation("EQ-OPER-ULAM-004")
    def __init__(
        self, system: ExpandingMap, basis: Steps | Polynomials | Pieces
    ) -> None:
        """Compute the approximation and its bounds.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        self.system, self._basis = system, basis
        self._memory = memory_of(system)
        self._values = basis.solved(None)
        mass = basis.integral(self._values, _ONE, *map(Interval, system.domain))
        self._values = [v / mass.midpoint for v in self._values]
        mass = basis.integral(self._values, _ONE, *map(Interval, system.domain))
        size, variation = basis.leftover(self._values, None)
        error, change = self._memory.inverse(size / mass, variation / mass)
        # The approximation has the integral one up to rounding.
        slack = (mass - 1.0).magnitude
        total, wobble = basis.norms(self._values)
        self._slack = (slack * total * 1.01).hi
        self.error = (error + self._slack).hi
        self.variation_error = (change + slack * wobble * 1.01).hi
        self.mixing_steps, self.mixing_factor = self._memory.rate()

    @_equation("EQ-OPER-ULAM-004")
    def __call__(self, x: float) -> Interval:
        """Return an enclosure of the density at a point.

        Raises:
            ValueError: If the point is outside of the domain.

        References:
            [EQ-OPER-ULAM-004]. No other equation is evaluated.

        """
        if not self.system.domain[0] <= x <= self.system.domain[1]:
            raise ValueError("the point is outside of the domain")
        found: Interval = self._basis.value(self._values, Interval(x)) + _SIGNED * (
            self.variation_error
            + self.error / (self.system.domain[1] - self.system.domain[0])
        )
        return found

    @_equation("EQ-OPER-ULAM-005")
    def probability(self, low: Number, high: Number) -> Interval:
        """Return an enclosure of the share of time between two points.

        Raises:
            ValueError: If the points are not in the domain in ascending order.

        References:
            [EQ-OPER-ULAM-005]. No other equation is evaluated.

        """
        a, b = interval_of(low), interval_of(high)
        if not (
            self.system.domain[0] <= a.lo
            and a.hi <= b.lo
            and b.hi <= self.system.domain[1]
        ):
            raise ValueError("the points must lie in the domain in ascending order")
        inside = self._basis.integral(self._values, _ONE, a, b)
        found = inside + _SIGNED * (0.5 * Interval(self.error) + self._slack)
        return Interval(max(found.lo, 0.0), min(found.hi, 1.0))

    @_equation("EQ-OPER-ULAM-005")
    def mean(self, function: Function) -> Interval:
        """Return an enclosure of the mean of a function over long orbits.

        Args:
            function: A smooth function, written with operators and
                :class:`~uncertis.numerics.admath`.

        Equation:
            [EQ-OPER-ULAM-005].

        References:
            [EQ-OPER-ULAM-005]. No other equation is evaluated.

        """
        weight = trace_program(lambda x: (function(x[0]),), 1)
        ends = Interval(self.system.domain[0]), Interval(self.system.domain[1])
        values = _values_on(weight, *ends)
        inside = self._basis.integral(self._values, weight, *ends)
        return inside + self._doubt(values)

    @_equation("EQ-OPER-ULAM-005")
    def _doubt(self, values: Interval) -> Interval:
        """Return the error of a mean from the error of the density.

        The difference of the densities has the integral zero, so a constant may be
        taken from the function: half of its spread counts.

        References:
            [EQ-OPER-ULAM-005]. No other equation is evaluated.

        """
        slack = Interval(values.magnitude) * self._slack
        return _SIGNED * (
            Interval(self.error) * 0.5 * (Interval(values.hi) - values.lo) + slack
        )

    @_equation("EQ-OPER-ULAM-005")
    def lyapunov_exponent(self) -> Interval:
        """Return an enclosure of the mean of ``log |T'|``.

        Small errors of the start grow by its exponential per step.

        Equation:
            [EQ-OPER-ULAM-005].

        References:
            [EQ-OPER-ULAM-005]. No other equation is evaluated.

        """
        total = Interval(0.0)
        spread: Interval | None = None
        for branch in self.system.branches:
            weight = _log_slope(branch)
            total = total + self._basis.integral(
                self._values, weight, branch.left, branch.right
            )
            values = _values_on(weight, branch.left, branch.right)
            spread = values if spread is None else spread.hull(values)
        assert spread is not None
        return total + self._doubt(spread)

    @_equation("EQ-OPER-ULAM-006")
    def time_average_variance(self, function: Function) -> Interval:
        """Return an enclosure of the variance of time averages for one step.

        The mean of a function over ``n`` steps of an orbit is nearly normal, with the
        variance of the result divided by ``n``. It counts the dependence of successive
        points: ``sigma^2 = Var(phi) + 2 sum_k Cov(phi, phi(T^k))``.

        Args:
            function: A smooth function, as in :meth:`mean`.

        Equation:
            [EQ-OPER-ULAM-006].

        References:
            [EQ-OPER-ULAM-006]. No other equation is evaluated.

        """
        a, b = self.system.domain
        mean = self.mean(function)
        center = mean.midpoint
        off = (mean - center).magnitude
        weight = trace_program(lambda x: (function(x[0]) - center,), 1)
        values = _values_on(weight, Interval(a), Interval(b))
        swing = _swing(weight, a, b)
        start, known = self._basis.source(weight, swing, values.magnitude, self._values)
        rest: Any = known
        # ``w = phi f + L w`` sums the later values that belong to a starting point.
        w = self._basis.solved(start)
        size, variation = self._basis.leftover(w, rest)
        # The equation is solved with the approximate density and the approximate mean.
        height = self.variation_error + self.error / (b - a)
        _, wobble = self._basis.norms(self._values)
        size = size + Interval(values.magnitude) * self.error + off
        variation = (
            variation
            + Interval(swing) * height
            + (
                Interval(values.magnitude) * self.variation_error
                + Interval(off) * (wobble + self.variation_error)
            )
        )
        gap = self._memory.inverse(size, variation)[0]
        ends = Interval(a), Interval(b)
        later = self._basis.integral(w, weight, *ends)
        mass = self._basis.integral(w, _ONE, *ends)
        spread = 0.5 * (Interval(values.hi) - values.lo) + off
        total = later + _SIGNED * off * mass + _SIGNED * spread * gap
        square = (
            self.mean(lambda x: (function(x) - center) ** 2)
            - Interval(0.0, off).square()
        )
        found = 2.0 * total - square
        return Interval(max(found.lo, 0.0), found.hi)


#: The function one, as a program.
_ONE = trace_program(lambda x: (1.0 + 0.0 * x[0],), 1)


@_equation("EQ-OPER-ULAM-003")
@_equation("EQ-OPER-ULAM-004")
@_source("REF-GALATOLO-NISOLI-2014", where=None, relation="background")
def invariant_density(
    system: ExpandingMap, *, degree: int | None = None, cells: int = 4096
) -> InvariantDensity:
    """Return the invariant density of an expanding map with proved bounds.

    Args:
        system: The map.
        degree: Degree of the polynomials for the density. If every branch covers the
            domain, one polynomial is used, by default of degree 40. Otherwise the
            density has jumps, and polynomials on pieces between the jumps are used, by
            default of degree 10. Zero asks for step functions on equal cells.
        cells: Number of cells of the step functions.

    Raises:
        ArithmeticError: If the map forgets too slowly for a bound.
        ValueError: If a setting is out of range.

    Equation:
        [EQ-OPER-ULAM-003], [EQ-OPER-ULAM-004].

    References:
        [EQ-OPER-ULAM-003], [EQ-OPER-ULAM-004], [REF-GALATOLO-NISOLI-2014]. No other
        equation is evaluated.

    """
    basis: Steps | Polynomials | Pieces
    if degree == 0:
        basis = Steps(system, integer_at_least(cells, "cells", minimum=16))
    elif system.covering:
        basis = Polynomials(system, integer_at_least(degree or 40, "degree"))
    else:
        basis = Pieces(system, integer_at_least(degree or 10, "degree"))
    return InvariantDensity(system, basis)


@_equation("EQ-OPER-ULAM-004")
def _log_slope(branch: Branch) -> Program:
    """Return ``log |T'|`` on a branch.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    slope, sign = branch.slope, branch.sign
    return trace_program(
        lambda x: (admath.log(sign * slope.evaluate(x, constant=enclose_constant)[0]),),
        1,
    )


@_equation("EQ-OPER-ULAM-006")
def _swing(program: Program, a: float, b: float) -> float:
    """Return an upper bound of the variation of a function.

    References:
        [EQ-OPER-ULAM-006]. No other equation is evaluated.

    """
    slope, total = program.jacobian(), Interval(0.0)
    for k in range(64):
        cell = Interval(a + (b - a) * k / 64, a + (b - a) * (k + 1) / 64)
        total = total + value_on(slope, cell).magnitude * Interval(cell.width)
    return total.hi


@_equation("EQ-OPER-ULAM-004")
def _values_on(program: Program, left: Interval, right: Interval) -> Interval:
    """Return an enclosure of the values of a function between two points.

    References:
        [EQ-OPER-ULAM-004]. No other equation is evaluated.

    """
    low, high, pieces = left.lo, right.hi, 64
    slope = program.jacobian()
    found: Interval | None = None
    for k in range(pieces):
        cell = Interval(
            low + (high - low) * k / pieces, low + (high - low) * (k + 1) / pieces
        )
        cell = cell.hull(Interval(low)) if k == 0 else cell
        cell = cell.hull(Interval(high)) if k == pieces - 1 else cell
        middle = Interval(cell.midpoint)
        value = value_on(program, middle) + value_on(slope, cell) * (cell - middle)
        found = value if found is None else found.hull(value)
    assert found is not None
    return found
