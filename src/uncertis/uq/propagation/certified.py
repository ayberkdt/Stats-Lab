"""Probabilities, quantiles and mean values with a proved error.

A Monte Carlo estimate has a sampling error, and a linearized one an unknown error.
Here the model is enclosed: on a box of inputs it is a polynomial plus an interval
that contains everything else, rounding included. The space of the inputs is divided
until the probability of the undecided part is small. The result is a pair of
numbers, and the true probability lies between them, as a mathematical statement
about the equations as they are written ([EQ-CERT-PROB-001]).

The model may contain a differential equation, because
:func:`~uncertis.numerics.verified.verified_flow_map` accepts and returns the same
polynomials. Inputs that are only known to lie in an interval need no distribution;
the bounds then hold for each of their values.

Main entry points:
    ``certify_probability``: ``P(g(X) <= t)``.
    ``certify_quantile``: the value that is exceeded with a given probability.
    ``certify_mean``: ``E g(X)``.

Assumptions:
    Independent inputs with one of the laws normal, lognormal, uniform and
    exponential, or intervals. Other laws and dependence are written as functions of
    these. A model of operators and :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - The proof covers the calculation, not the model and not the laws of the
      inputs. If a parameter of a law is not known, make it an interval input.
    - The number of boxes grows quickly with the number of inputs that matter. Up to
      four are practical; with more, reduce the accuracy or fix the unimportant ones.

References:
    [EQ-CERT-PROB-001], [EQ-CERT-PROB-002], [EQ-CERT-MEAN-001],
    [REF-ENSZER-ETAL-2011], [REF-MAKINO-BERZ-1999].

"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Any, Final, Protocol, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, integer_at_least, positive_real
from uncertis.numerics import admath
from uncertis.numerics.differential_algebra.monomials import monomial_basis
from uncertis.numerics.verified import (
    Interval,
    TaylorModel,
    UndecidedComparisonError,
    VerificationError,
    taylor_model,
    taylor_model_variables,
)
from uncertis.stats.distributions import Exponential, LogNormal, Normal, Uniform
from uncertis.uq.modeling import IntervalInput

__all__ = [
    "CertifiedBounds",
    "certify_mean",
    "certify_probability",
    "certify_quantile",
]

Pair = tuple[float, float]
Model = Callable[[Sequence[Any]], Any]

# The functions of admath with interval arguments.
_MATH: Final[Any] = admath
# End points of boxes are multiples of 2^-6, so that halving a box is exact.
_GRID: Final = 64.0
_LOOSE: Final = 1.0 + 2.0**-38
_FAILURES: Final = (
    ValueError,
    ArithmeticError,
    UndecidedComparisonError,
    VerificationError,
)


@dataclass(frozen=True, slots=True)
class CertifiedBounds:
    """Two numbers with the true value between them.

    Attributes:
        lower: Lower bound.
        upper: Upper bound.
        outside: Probability of the part of the input space that was left out. For a
            probability or a quantile it is already contained in the bounds.
        open: The part of the width that more boxes would remove. The rest of the
            width comes from interval inputs.
        boxes: Number of boxes that were examined.
        models: Number of times the model was enclosed.
        converged: Whether ``open`` is below the tolerance.

    References:
        [EQ-CERT-PROB-001].

    """

    lower: float
    upper: float
    outside: float
    open: float
    boxes: int
    models: int
    converged: bool

    @property
    @_equation("EQ-CERT-PROB-001")
    def width(self) -> float:
        """Return the distance of the bounds.

        References:
            [EQ-CERT-PROB-001]. A difference.

        """
        return self.upper - self.lower

    @_equation("EQ-CERT-PROB-001")
    def __contains__(self, value: float) -> bool:
        """Return whether a number lies between the bounds.

        References:
            [EQ-CERT-PROB-001]. No equation is evaluated.

        """
        return self.lower <= value <= self.upper


@_equation("EQ-CERT-PROB-001")
def _down(x: float) -> float:
    """Return the next smaller double.

    References:
        [EQ-CERT-PROB-001]. No equation is evaluated.

    """
    return math.nextafter(x, -math.inf)


@_equation("EQ-CERT-PROB-001")
def _up(x: float) -> float:
    """Return the next larger double.

    References:
        [EQ-CERT-PROB-001]. No equation is evaluated.

    """
    return math.nextafter(x, math.inf)


class _Base(Protocol):
    """A standard law: masses, densities and a cut of its tails.

    References:
        [EQ-CERT-PROB-001].

    """

    @_equation("EQ-CERT-PROB-001")
    def cut(self, level: float) -> Pair:
        """Return an interval that leaves out at most ``level``.

        References:
            [EQ-CERT-PROB-001]. The tails are bounded.

        """

    @_equation("EQ-CERT-PROB-001")
    def outside(self, low: float, high: float) -> float:
        """Return an upper bound of the probability outside of an interval.

        References:
            [EQ-CERT-PROB-001]. The tails are bounded.

        """

    @_equation("EQ-CERT-PROB-001")
    def mass(self, low: float, high: float) -> Interval:
        """Return the probability of an interval.

        References:
            [EQ-CERT-PROB-001]. A difference of the distribution function.

        """

    @_equation("EQ-CERT-PROB-001")
    def density(self, z: Any) -> Any:
        """Return the density.

        References:
            [EQ-CERT-PROB-001]. It also accepts intervals and Taylor models.

        """


class _StandardNormal:
    """The normal law with mean zero and variance one.

    References:
        [EQ-CERT-PROB-001].

    """

    @_equation("EQ-CERT-PROB-001")
    def cut(self, level: float) -> Pair:
        """Return a symmetric interval that leaves out at most ``level``.

        References:
            [EQ-CERT-PROB-001]. The first multiple of 1/16 that is sufficient.

        """
        z = 1.0
        while self.outside(-z, z) > level:
            z += 0.0625
            if z > 38.0:
                raise ValueError("the tolerance is too small for a normal input")
        return -z, z

    @_equation("EQ-CERT-PROB-001")
    def outside(self, low: float, high: float) -> float:
        """Return an upper bound of the probability of both tails.

        References:
            [EQ-CERT-PROB-001]. Two values of ``erfc``.

        """
        return (_tail(-low) + _tail(high)).hi

    @_equation("EQ-CERT-PROB-001")
    def mass(self, low: float, high: float) -> Interval:
        """Return the probability of an interval.

        References:
            [EQ-CERT-PROB-001]. The form without cancellation is chosen.

        """
        if low >= 0.0:
            return _tail(low) - _tail(high)
        if high <= 0.0:
            return _tail(-high) - _tail(-low)
        return 1.0 - _tail(-low) - _tail(high)

    @_equation("EQ-CERT-PROB-001")
    def density(self, z: Any) -> Any:
        """Return ``exp(-z^2/2) / sqrt(2 pi)``.

        References:
            [EQ-CERT-PROB-001]. The normal density.

        """
        return _MATH.exp(-0.5 * z**2) * (1.0 / _MATH.sqrt(2.0 * Interval.pi()))


class _StandardUniform:
    """The uniform law on ``[-1, 1]``.

    References:
        [EQ-CERT-PROB-001].

    """

    @_equation("EQ-CERT-PROB-001")
    def cut(self, level: float) -> Pair:
        """Return the whole interval.

        References:
            [EQ-CERT-PROB-001]. No equation is evaluated.

        """
        return -1.0, 1.0

    @_equation("EQ-CERT-PROB-001")
    def outside(self, low: float, high: float) -> float:
        """Return zero.

        References:
            [EQ-CERT-PROB-001]. No equation is evaluated.

        """
        return 0.0

    @_equation("EQ-CERT-PROB-001")
    def mass(self, low: float, high: float) -> Interval:
        """Return half of the length.

        References:
            [EQ-CERT-PROB-001]. The uniform law.

        """
        return (Interval(high) - low) * 0.5

    @_equation("EQ-CERT-PROB-001")
    def density(self, z: Any) -> Any:
        """Return one half.

        References:
            [EQ-CERT-PROB-001]. The uniform law.

        """
        return z * 0.0 + 0.5


class _StandardExponential:
    """The exponential law with mean one.

    References:
        [EQ-CERT-PROB-001].

    """

    @_equation("EQ-CERT-PROB-001")
    def cut(self, level: float) -> Pair:
        """Return an interval from zero that leaves out at most ``level``.

        References:
            [EQ-CERT-PROB-001]. The logarithm of the level, rounded up.

        """
        z = math.ceil((1.0 - math.log(level)) * _GRID) / _GRID
        return 0.0, z

    @_equation("EQ-CERT-PROB-001")
    def outside(self, low: float, high: float) -> float:
        """Return an upper bound of the probability of the tail.

        References:
            [EQ-CERT-PROB-001]. ``exp(-z)``.

        """
        return float(_MATH.exp(Interval(-high)).hi)

    @_equation("EQ-CERT-PROB-001")
    def mass(self, low: float, high: float) -> Interval:
        """Return the probability of an interval.

        References:
            [EQ-CERT-PROB-001]. ``-exp(-a) (exp(a - b) - 1)``.

        """
        first = cast(Interval, _MATH.exp(Interval(-low)))
        return -first * cast(Interval, _MATH.expm1(Interval(low) - high))

    @_equation("EQ-CERT-PROB-001")
    def density(self, z: Any) -> Any:
        """Return ``exp(-z)``.

        References:
            [EQ-CERT-PROB-001]. The exponential law.

        """
        return _MATH.exp(-z)


@_equation("EQ-CERT-PROB-001")
def _tail(z: float) -> Interval:
    """Return the probability that a standard normal number exceeds ``z``.

    References:
        [EQ-CERT-PROB-001]. ``erfc(z / sqrt 2) / 2``.

    """
    ratio = Interval(z) / cast(Interval, _MATH.sqrt(Interval(2.0)))
    return 0.5 * cast(Interval, _MATH.erfc(ratio))


@dataclass(frozen=True, slots=True)
class _Input:
    """One input as a function of a standard variable, or an interval.

    References:
        [EQ-CERT-PROB-001].

    """

    base: _Base | None
    physical: Callable[[Any], Any]
    box: Pair


@_equation("EQ-CERT-PROB-001")
def _as_input(given: object, position: int, level: float) -> _Input:
    """Return an input in its standard form.

    Raises:
        TypeError: If the law is not supported.

    References:
        [EQ-CERT-PROB-001]. ``mu + sigma z``, its exponential, or a linear map.

    """
    if isinstance(given, (Normal, LogNormal)):
        mu, sigma = given.mu, given.sigma
        normal = _StandardNormal()
        if isinstance(given, Normal):
            return _Input(normal, lambda z: mu + sigma * z, normal.cut(level))
        return _Input(normal, lambda z: admath.exp(mu + sigma * z), normal.cut(level))
    if isinstance(given, Uniform):
        low, half = given.lower, (Interval(given.upper) - given.lower) * 0.5
        return _Input(_StandardUniform(), lambda z: (z + 1.0) * half + low, (-1.0, 1.0))
    if isinstance(given, Exponential):
        rate = given.rate
        exponential = _StandardExponential()
        return _Input(exponential, lambda z: z / rate, exponential.cut(level))
    if isinstance(given, IntervalInput):
        given = (given.lower, given.upper)
    if isinstance(given, Interval):
        given = (given.lo, given.hi)
    if isinstance(given, (tuple, list)) and len(given) == 2:
        low, high = finite_real(given[0], "interval"), finite_real(given[1], "interval")
        if low <= high:
            return _Input(None, lambda x: x, (low, high))
    raise TypeError(
        f"input {position} must be a Normal, LogNormal, Uniform or Exponential law or "
        "an interval; write other laws as functions of these"
    )


@dataclass(frozen=True, slots=True)
class _Tables:
    """Positions of monomials and the factors of a halved box.

    References:
        [EQ-CERT-PROB-002].

    """

    exponents: tuple[tuple[int, ...], ...]
    place: dict[tuple[int, ...], int]
    linear: tuple[int, ...]
    even: tuple[int, ...]
    odd: tuple[int, ...]
    touching: tuple[tuple[int, ...], ...]
    halves: tuple[tuple[tuple[tuple[int, int, float], ...], ...], ...]


@lru_cache(maxsize=32)
@_equation("EQ-CERT-PROB-002")
def _tables(dimension: int, order: int) -> _Tables:
    """Return the tables of all monomials up to an order.

    References:
        [EQ-CERT-PROB-002]. With ``s = (t + e)/2``, ``e = -1`` or ``1``:
        ``s^k = 2^-k sum_j C(k, j) e^(k-j) t^j``.

    """
    exponents = tuple(monomial_basis(dimension, order).exponents)
    place = {alpha: k for k, alpha in enumerate(exponents)}
    unit = [tuple(int(i == j) for j in range(dimension)) for i in range(dimension)]
    higher = [k for k, alpha in enumerate(exponents) if sum(alpha) > 1]
    halves = []
    for i in range(dimension):
        sides = []
        for e in (-1, 1):
            line = []
            for source, alpha in enumerate(exponents):
                k = alpha[i]
                for j in range(k + 1):
                    target = place[(*alpha[:i], j, *alpha[i + 1 :])]
                    factor = math.comb(k, j) * e ** (k - j) * 2.0**-k
                    line.append((target, source, factor))
            sides.append(tuple(line))
        halves.append(tuple(sides))
    return _Tables(
        exponents=exponents,
        place=place,
        linear=tuple(place[u] for u in unit),
        even=tuple(k for k in higher if all(a % 2 == 0 for a in exponents[k])),
        odd=tuple(k for k in higher if any(a % 2 for a in exponents[k])),
        touching=tuple(
            tuple(k for k in higher if exponents[k][i]) for i in range(dimension)
        ),
        halves=tuple(halves),
    )


@_equation("EQ-CERT-PROB-002")
def half_space_share(slopes: Sequence[float], level: float) -> Pair:
    """Return which part of ``[-1, 1]^n`` satisfies ``a . s <= t``.

    Args:
        slopes: ``a``.
        level: ``t``.

    Returns:
        Two doubles around the exact number.

    Equation:
        [EQ-CERT-PROB-002].

    References:
        [EQ-CERT-PROB-002]. The sum over the corners is evaluated with integers, so
        that no cancellation occurs.

    """
    steep = [abs(a) for a in slopes if a]
    if not steep:
        return (1.0, 1.0) if level >= 0.0 else (0.0, 0.0)
    if not math.isfinite(level):
        return (1.0, 1.0) if level > 0.0 else (0.0, 0.0)
    ratios = [v.as_integer_ratio() for v in (level, *steep)]
    scale = max(d for _, d in ratios)
    top, *sizes = (n * (scale // d) for n, d in ratios)
    top += sum(sizes)
    n = len(sizes)
    if top <= 0:
        return 0.0, 0.0
    if top >= 2 * sum(sizes):
        return 1.0, 1.0
    total = 0
    for count in range(n + 1):
        sign = -1 if count % 2 else 1
        for chosen in combinations(sizes, count):
            rest = top - 2 * sum(chosen)
            if rest > 0:
                total += sign * rest**n
    share = total / (math.factorial(n) * 2**n * math.prod(sizes))
    return max(_down(share), 0.0), min(_up(share), 1.0)


class _Part:
    """A box of the standard variables with the model on it.

    References:
        [EQ-CERT-PROB-001].

    """

    __slots__ = (
        "axis",
        "box",
        "coefficients",
        "home",
        "loose",
        "lower",
        "rest",
        "upper",
    )

    @_equation("EQ-CERT-PROB-001")
    def __init__(
        self,
        box: tuple[Pair, ...],
        coefficients: list[float] | None,
        rest: Pair,
        home: tuple[Pair, ...],
    ) -> None:
        """Store the polynomial, its interval and the box where both were made.

        References:
            [EQ-CERT-PROB-001]. No equation is evaluated.

        """
        self.box = box
        self.coefficients = coefficients
        self.rest = rest
        self.home = home
        self.lower = self.upper = self.loose = 0.0
        self.axis = 0


class _Certifier:
    """The enclosed model with the masses of all boxes.

    References:
        [EQ-CERT-PROB-001], [REF-ENSZER-ETAL-2011].

    """

    __slots__ = (
        "_known",
        "_sides",
        "chance",
        "inputs",
        "limit",
        "model",
        "order",
        "outside",
        "root",
        "tables",
        "used",
    )

    @_equation("EQ-CERT-PROB-001")
    def __init__(
        self,
        model: Model,
        inputs: Sequence[object],
        order: int,
        level: float,
        limit: int,
    ) -> None:
        """Prepare the inputs and cut their tails.

        Raises:
            ValueError: If there is no random input.

        References:
            [EQ-CERT-PROB-001]. The union bound for the tails.

        """
        self.inputs = [_as_input(v, i, level) for i, v in enumerate(inputs)]
        self.chance = [i for i, v in enumerate(self.inputs) if v.base is not None]
        if not self.chance:
            raise ValueError("at least one input needs a law")
        self.root = tuple(v.box for v in self.inputs)
        self.outside = _up(
            math.fsum(v.base.outside(*v.box) for v in self.inputs if v.base is not None)
            * _LOOSE
        )
        self.model = model
        self.order = integer_at_least(order, "order")
        self.limit = integer_at_least(limit, "max_models")
        self.tables = _tables(len(self.inputs), self.order)
        self.used = 0
        self._known: dict[tuple[Pair, ...], tuple[list[float] | None, Pair]] = {}
        self._sides: dict[tuple[int, float, float], tuple[float, ...]] = {}

    @_equation("EQ-CERT-PROB-001")
    def enclosed(self, box: tuple[Pair, ...]) -> _Part:
        """Return the model on a box, or a part without one if this fails.

        References:
            [EQ-CERT-PROB-001]. The model runs with Taylor models. A failure, such as
            a divisor that may be zero, leaves the box undecided.

        """
        if box not in self._known:
            self.used += 1
            found: tuple[list[float] | None, Pair] = (None, (0.0, 0.0))
            try:
                variables = taylor_model_variables(box, self.order)
                value = self.model(
                    [v.physical(z) for v, z in zip(self.inputs, variables, strict=True)]
                )
                if not isinstance(value, TaylorModel):
                    value = variables[0] * 0.0 + value
                rest = value.remainder
                if math.isfinite(rest.lo) and math.isfinite(rest.hi):
                    line = [0.0] * len(self.tables.exponents)
                    for alpha, c in value.polynomial.coefficients().items():
                        line[self.tables.place[alpha]] = float(c)
                    if all(map(math.isfinite, line)):
                        found = (line, (rest.lo, rest.hi))
            except _FAILURES:
                pass
            self._known[box] = found
        coefficients, rest_pair = self._known[box]
        return _Part(box, coefficients, rest_pair, box)

    @_equation("EQ-CERT-PROB-001")
    def side(self, axis: int, low: float, high: float) -> tuple[float, ...]:
        """Return the bounds of the mass and of density times length on a side.

        References:
            [EQ-CERT-PROB-001]. Both are stored, because many boxes share a side.

        """
        key = (axis, low, high)
        if key not in self._sides:
            base = self.inputs[axis].base
            if base is None:
                self._sides[key] = (1.0, 1.0, 1.0, 1.0)
            else:
                mass = base.mass(low, high)
                heavy = base.density(Interval(low, high)) * (Interval(high) - low)
                self._sides[key] = (
                    max(mass.lo, 0.0),
                    min(mass.hi, 1.0),
                    max(heavy.lo, 0.0),
                    heavy.hi,
                )
        return self._sides[key]

    @_equation("EQ-CERT-PROB-002")
    def half(self, part: _Part, axis: int, side: int) -> _Part:
        """Return one half of a part along an axis.

        References:
            [EQ-CERT-PROB-002]. The polynomial is written in the variables of the
            half. The rounding error of the coefficients is added to the interval.

        """
        low, high = part.box[axis]
        middle = 0.5 * (low + high)
        pair = (middle, high) if side else (low, middle)
        box = (*part.box[:axis], pair, *part.box[axis + 1 :])
        old = part.coefficients
        if old is None:
            return self.enclosed(box)
        fresh = [0.0] * len(old)
        for target, source, factor in self.tables.halves[axis][side]:
            fresh[target] += factor * old[source]
        slack = (self.order + 3) * 2.0**-53 * sum(map(abs, old)) * _LOOSE + 1e-300
        rest = (_down(part.rest[0] - slack), _up(part.rest[1] + slack))
        return _Part(box, fresh, rest, part.home)

    @_equation("EQ-CERT-PROB-001")
    @_equation("EQ-CERT-PROB-002")
    def judge(self, part: _Part, threshold: float) -> None:
        """Set the bounds of the probability of the event inside a part.

        Equation:
            [EQ-CERT-PROB-001], [EQ-CERT-PROB-002].

        References:
            [EQ-CERT-PROB-001], [EQ-CERT-PROB-002]. The part of the box on which the
            linear terms decide is known exactly; the density varies between two
            bounds.

        """
        sides = [self.side(i, *part.box[i]) for i in self.chance]
        mass_low = mass_high = 1.0
        for a, b, _, _ in sides:
            mass_low, mass_high = _down(mass_low * a), _up(mass_high * b)
        mass_low = max(mass_low, 0.0)
        c = part.coefficients
        if c is None:
            part.lower, part.upper = 0.0, mass_high
            part.loose = mass_high
            part.axis = max(
                self.chance, key=lambda i: _relative(part.box[i], self.root[i])
            )
            return
        tables = self.tables
        slopes = [c[k] for k in tables.linear]
        chance = [slopes[i] for i in self.chance]
        apart = sum(abs(a) for i, a in enumerate(slopes) if i not in self.chance)
        even = [c[k] for k in tables.even]
        wild = sum(abs(c[k]) for k in tables.odd)
        dip = sum(v for v in even if v < 0.0) - wild
        rise = sum(v for v in even if v > 0.0) + wild
        size = abs(c[0]) + abs(threshold) + rise - dip + apart
        slack = 2.0**-40 * size + 1e-300
        center = threshold - c[0]
        less = part.rest[1] + rise + slack
        more = slack - part.rest[0] - dip
        light = heavy = 1.0
        spread = []
        for i, (a, b, p, q) in zip(self.chance, sides, strict=True):
            idle = not slopes[i] and not any(c[k] for k in tables.touching[i])
            spread.append(0.0 if idle else (q - p) / (q + p))
            light = _down(light * (a if idle else p))
            heavy = _up(heavy * (b if idle else q))
        light = max(light, 0.0)

        @_equation("EQ-CERT-PROB-001")
        def bounds(level: float) -> Pair:
            """Return the bounds of the probability for one value of the level.

            References:
                [EQ-CERT-PROB-001]. Density times volume, or the mass without it.

            """
            sure, _ = half_space_share(chance, level - less)
            _, possible = half_space_share(chance, level + more)
            low = max(
                _down(light * sure), _down(mass_low - _up(heavy * _up(1.0 - sure))), 0.0
            )
            high = min(
                _up(heavy * possible),
                _up(mass_high - _down(light * _down(1.0 - possible))),
                mass_high,
            )
            return low, max(low, high)

        part.lower, part.upper = bounds(center)
        part.loose = part.upper - part.lower
        if apart:
            # Interval inputs move the plane. The event is sure if it happens for the
            # worst value and possible if it happens for the best one. Only the errors
            # of these two probabilities can be reduced.
            worst, best = bounds(center - apart), bounds(center + apart)
            part.lower, part.upper = worst[0], best[1]
            part.loose = (worst[1] - worst[0]) + (best[1] - best[0])
        part.axis = self._best_axis(part, chance, spread, center, apart)

    @_equation("EQ-CERT-PROB-001")
    def _best_axis(
        self,
        part: _Part,
        slopes: Sequence[float],
        spread: Sequence[float],
        center: float,
        apart: float,
    ) -> int:
        """Return the axis along which halving removes most of the open probability.

        References:
            [EQ-CERT-PROB-001]. The open probability is about the mass times the
            nonlinear terms and the variation of the density, divided by the size of
            the linear terms. A half that is decided costs no further boxes.

        """
        c = part.coefficients
        assert c is not None
        tables = self.tables
        size = sum(map(abs, slopes))
        curved = sum(abs(c[k]) for k in (*tables.even, *tables.odd))
        varied = sum(v * abs(a) for v, a in zip(spread, slopes, strict=True))
        best, found = math.inf, self.chance[0]
        for k, i in enumerate(self.chance):
            step = 0.5 * abs(slopes[k])
            reach = size - step + curved
            crossing = sum(
                min(abs(center + e * step - apart), abs(center + e * step + apart))
                < reach
                for e in (-1.0, 1.0)
            )
            left = curved - 0.5 * sum(abs(c[j]) for j in tables.touching[i])
            left += varied - 0.75 * spread[k] * abs(slopes[k])
            value = crossing**2 * left / (size - step + 1e-300)
            value *= 1.0 - 0.01 * _relative(part.box[i], self.root[i])
            if value < best:
                best, found = value, i
        return found

    @_equation("EQ-CERT-PROB-001")
    def examined(self, part: _Part, threshold: float) -> _Part:
        """Return a part with its bounds, with a new model where the old is too wide.

        References:
            [EQ-CERT-PROB-001]. The interval of a model belongs to the box for which
            it was made. When it exceeds the nonlinear terms of a smaller box, the
            model is enclosed again on a box between the two. All parts in that box
            share it.

        """
        self.judge(part, threshold)
        while part.loose > 0.0 and part.coefficients is not None:
            c = part.coefficients
            curved = sum(abs(c[k]) for k in (*self.tables.even, *self.tables.odd))
            steep = sum(abs(c[k]) for k in self.tables.linear)
            share = part.loose / max(part.upper, 1e-300)
            gap = part.rest[1] - part.rest[0]
            if share < 1e-9 or gap <= max(0.2 * curved, 0.1 * share * steep):
                break
            home = tuple(
                _nearer(old, new) for old, new in zip(part.home, part.box, strict=True)
            )
            if home == part.home or (
                home not in self._known and self.used >= self.limit
            ):
                break
            other = self.enclosed(home)
            while other.coefficients is not None and other.box != part.box:
                axis = next(i for i, v in enumerate(other.box) if v != part.box[i])
                low, high = other.box[axis]
                side = int(part.box[axis][0] >= 0.5 * (low + high))
                other = self.half(other, axis, side)
            if other.coefficients is None:
                break
            self.judge(other, threshold)
            part = other
        return part


@_equation("EQ-CERT-PROB-001")
def _nearer(old: Pair, new: Pair) -> Pair:
    """Return the half of a side that contains another side, if one does.

    References:
        [EQ-CERT-PROB-001]. No equation is evaluated.

    """
    middle = 0.5 * (old[0] + old[1])
    if new == old:
        return old
    if new[1] <= middle:
        return old[0], middle
    if new[0] >= middle:
        return middle, old[1]
    return old


@_equation("EQ-CERT-PROB-001")
def _relative(box: Pair, root: Pair) -> float:
    """Return the length of a side relative to the whole side.

    References:
        [EQ-CERT-PROB-001]. No equation is evaluated.

    """
    return (box[1] - box[0]) / max(root[1] - root[0], 1e-300)


@_equation("EQ-CERT-PROB-001")
@_source("REF-ENSZER-ETAL-2011", where=None, relation="background")
def _probability(
    certifier: _Certifier, threshold: float, tolerance: float, max_boxes: int
) -> CertifiedBounds:
    """Divide the space of the inputs until the probability is known.

    References:
        [EQ-CERT-PROB-001], [REF-ENSZER-ETAL-2011]. The part with the largest open
        probability is divided first.

    """
    first = certifier.examined(certifier.enclosed(certifier.root), threshold)
    waiting = [(-first.loose, 0, first)]
    lows: list[float] = []
    highs: list[float] = []
    loose, count = first.loose, 1
    goal = tolerance - certifier.outside
    while waiting and loose > goal and count < max_boxes:
        _, _, part = heapq.heappop(waiting)
        loose -= part.loose
        for side in (0, 1):
            half = certifier.half(part, part.axis, side)
            fresh = certifier.examined(half, threshold)
            count += 1
            if fresh.loose > 0.0:
                loose += fresh.loose
                heapq.heappush(waiting, (-fresh.loose, count, fresh))
            else:
                lows.append(fresh.lower)
                highs.append(fresh.upper)
    lows += [p.lower for _, _, p in waiting]
    highs += [p.upper for _, _, p in waiting]
    still = _up(math.fsum(p.loose for _, _, p in waiting)) if waiting else 0.0
    return CertifiedBounds(
        lower=max(_down(math.fsum(lows)), 0.0),
        upper=min(_up(math.fsum([*highs, certifier.outside])), 1.0),
        outside=certifier.outside,
        open=still + certifier.outside,
        boxes=count,
        models=certifier.used,
        converged=still <= goal,
    )


@_equation("EQ-CERT-PROB-001")
@_equation("EQ-CERT-PROB-002")
@_source("REF-ENSZER-ETAL-2011", where=None, relation="background")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def certify_probability(
    model: Model,
    inputs: Sequence[object],
    threshold: float = 0.0,
    *,
    tolerance: float = 1e-3,
    order: int = 5,
    max_boxes: int = 50_000,
    max_models: int = 5_000,
) -> CertifiedBounds:
    """Return proved bounds of ``P(g(X) <= t)``.

    Args:
        model: ``g(x)`` for the list ``x`` of all inputs.
        inputs: A law or an interval for every input. The laws are independent.
        threshold: ``t``.
        tolerance: Largest width of the bounds that is not caused by intervals.
        order: Degree of the polynomials that enclose the model.
        max_boxes: Largest number of boxes.
        max_models: Largest number of enclosures of the model. A model with a
            differential equation is expensive, and a smaller number is useful.

    Returns:
        The bounds. They are valid also when ``converged`` is false.

    Raises:
        TypeError: If an input is not supported.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-CERT-PROB-001], [EQ-CERT-PROB-002].

    References:
        [EQ-CERT-PROB-001], [EQ-CERT-PROB-002], [REF-ENSZER-ETAL-2011],
        [REF-MAKINO-BERZ-1999].

    """
    goal = positive_real(tolerance, "tolerance")
    level = min(goal, 1.0) / (20.0 * max(len(inputs), 1))
    certifier = _Certifier(model, inputs, order, level, max_models)
    return _probability(
        certifier,
        finite_real(threshold, "threshold"),
        goal,
        integer_at_least(max_boxes, "max_boxes"),
    )


@_equation("EQ-CERT-PROB-001")
@_source("REF-ENSZER-ETAL-2011", where=None, relation="background")
def certify_quantile(
    model: Model,
    inputs: Sequence[object],
    probability: float,
    *,
    tolerance: float = 1e-3,
    order: int = 5,
    max_boxes: int = 50_000,
    max_models: int = 5_000,
) -> CertifiedBounds:
    """Return proved bounds of a quantile of ``g(X)``.

    The lower bound is a number that is exceeded with more than ``1 - p``, the upper
    bound one that is exceeded with at most ``1 - p``.

    Args:
        model: ``g(x)`` for the list ``x`` of all inputs.
        inputs: A law or an interval for every input. The laws are independent.
        probability: ``p``.
        tolerance: Accuracy in terms of the probability. The bounds are quantiles for
            probabilities at most this far from ``p``, as far as intervals allow.
        order: Degree of the polynomials that enclose the model.
        max_boxes: Largest number of boxes for one probability.
        max_models: Largest number of enclosures of the model.

    Returns:
        The bounds of the quantile.

    Raises:
        ArithmeticError: If the model cannot be enclosed or the bounds are not found.
        TypeError: If an input is not supported.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-CERT-PROB-001].

    References:
        [EQ-CERT-PROB-001], [REF-ENSZER-ETAL-2011]. The distribution function is
        monotone, so that one certified probability on each side is sufficient.

    """
    p = finite_real(probability, "probability")
    goal = positive_real(tolerance, "tolerance")
    if not 0.0 < p < 1.0 or goal >= 2.0 * min(p, 1.0 - p):
        raise ValueError("probability must lie in (0, 1), away from the ends")
    level = goal / (40.0 * max(len(inputs), 1))
    certifier = _Certifier(model, inputs, order, level, max_models)
    boxes = integer_at_least(max_boxes, "max_boxes")
    whole = certifier.enclosed(certifier.root)
    if whole.coefficients is None:
        raise ArithmeticError("the model cannot be enclosed on the whole input space")
    size = _up(math.fsum(map(abs, whole.coefficients[1:])) * _LOOSE)
    ends = [
        whole.coefficients[0] - size + whole.rest[0],
        whole.coefficients[0] + size + whole.rest[1],
    ]
    found: list[tuple[float, CertifiedBounds]] = []

    @_equation("EQ-CERT-PROB-001")
    def at(value: float) -> CertifiedBounds:
        """Return the bounds of the distribution function at a value.

        References:
            [EQ-CERT-PROB-001]. The enclosures of the model are used again.

        """
        found.append((value, _probability(certifier, value, 0.5 * goal, boxes)))
        return found[-1][1]

    results = []
    for upper in (False, True):
        low, high = ends
        for _ in range(60):
            middle = 0.5 * (low + high)
            here = at(middle)
            # For the lower end F(q) < p must be sure, for the upper one F(q) >= p.
            if (here.lower >= p) if upper else (here.upper >= p):
                high = middle
            else:
                low = middle
            near = here.lower if upper else here.upper
            if abs(near - p) <= 0.05 * goal and (near >= p) == upper:
                low, high = (low, middle) if upper else (middle, high)
                break
        results.append(high if upper else low)
    return CertifiedBounds(
        lower=results[0],
        upper=results[1],
        outside=certifier.outside,
        open=max(b.open for _, b in found),
        boxes=sum(b.boxes for _, b in found),
        models=certifier.used,
        converged=all(b.converged for _, b in found),
    )


@_equation("EQ-CERT-MEAN-001")
def _moments(base: _Base, low: float, high: float, order: int) -> list[Interval]:
    """Return ``int s^k dF`` over a side with ``s`` in ``[-1, 1]``.

    References:
        [EQ-CERT-MEAN-001]. The density is a polynomial with a proved rest on pieces
        of the length one half or less.

    """
    # A power of two, so that the ends of all pieces are exact numbers.
    pieces = 1
    while high - low > 0.5 * pieces:
        pieces *= 2
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    total = [Interval(0.0)] * (order + 1)
    for k in range(pieces):
        a = low + (high - low) * k / pieces
        b = low + (high - low) * (k + 1) / pieces
        model = taylor_model(lambda z: base.density(z[0]), [(a, b)], 12)
        center, radius = 0.5 * (Interval(a) + b), 0.5 * (Interval(b) - a)
        line = [Interval(0.0)] * 13
        for (j,), c in model.polynomial.coefficients().items():
            line[j] = Interval(float(c))
        # s = shift + slope t for the variable t of the piece.
        shift, slope = (center - middle) / half, radius / half
        for power in range(order + 1):
            area = Interval(0.0)
            for j in range(0, len(line), 2):
                area = area + line[j] * (Interval(2.0) / (j + 1))
            rest = 2.0 * model.remainder.magnitude
            total[power] = total[power] + radius * (area + Interval(-rest, rest))
            line = [
                shift * v + (slope * line[j - 1] if j else 0.0)
                for j, v in enumerate([*line, Interval(0.0)])
            ]
    return total


@_equation("EQ-CERT-MEAN-001")
@_source("REF-ENSZER-ETAL-2011", where=None, relation="background")
@_source("REF-MAKINO-BERZ-1999", where=None, relation="background")
def certify_mean(
    model: Model,
    inputs: Sequence[object],
    *,
    tolerance: float = 1e-6,
    limits: Pair | None = None,
    outside: float = 1e-12,
    order: int = 5,
    max_models: int = 5_000,
) -> CertifiedBounds:
    """Return proved bounds of ``E g(X)``.

    A smooth model is integrated as a polynomial with exact moments, so that few
    boxes give many digits.

    Args:
        model: ``g(x)`` for the list ``x`` of all inputs.
        inputs: A law or an interval for every input. The laws are independent.
        tolerance: Largest width that is not caused by intervals.
        limits: The smallest and largest value of ``g`` anywhere. With them the bounds
            hold for the whole space. Without them they hold for the integral over
            the part that has all but ``outside`` of the probability.
        outside: Probability that may be left out of the boxes.
        order: Degree of the polynomials that enclose the model.
        max_models: Largest number of enclosures of the model.

    Returns:
        The bounds.

    Raises:
        ArithmeticError: If the model cannot be enclosed on some box.
        TypeError: If an input is not supported.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-CERT-MEAN-001].

    References:
        [EQ-CERT-MEAN-001], [REF-ENSZER-ETAL-2011], [REF-MAKINO-BERZ-1999].

    """
    goal = positive_real(tolerance, "tolerance")
    level = positive_real(outside, "outside") / max(len(inputs), 1)
    certifier = _Certifier(model, inputs, order, level, max_models)
    tables, chance = certifier.tables, certifier.chance
    stored: dict[tuple[int, float, float], list[Interval]] = {}

    @_equation("EQ-CERT-MEAN-001")
    def integral(part: _Part) -> tuple[Interval, float, int]:
        """Return the integral over a part, its open width and the axis to halve.

        References:
            [EQ-CERT-MEAN-001]. Every monomial is a product of moments.

        """
        c = part.coefficients
        axis = max(chance, key=lambda i: _relative(part.box[i], certifier.root[i]))
        if c is None:
            return Interval(-math.inf, math.inf), math.inf, axis
        moments = []
        for i in chance:
            key = (i, *part.box[i])
            if key not in stored:
                base = certifier.inputs[i].base
                assert base is not None
                stored[key] = _moments(base, *part.box[i], order)
            moments.append(stored[key])
        total = Interval(0.0)
        for alpha, v in zip(tables.exponents, c, strict=True):
            if not v:
                continue
            term = Interval(v)
            for i, line in zip(chance, moments, strict=True):
                term = term * line[alpha[i]]
            free = [a for i, a in enumerate(alpha) if i not in chance and a]
            if free:
                even = all(a % 2 == 0 for a in free)
                term = term * Interval(0.0 if even else -1.0, 1.0)
            total = total + term
        mass = Interval(1.0)
        for line in moments:
            mass = mass * line[0]
        width = (part.rest[1] - part.rest[0]) * mass.hi
        top = [
            sum(
                abs(c[k])
                for k in tables.touching[i]
                if sum(tables.exponents[k]) == order
            )
            for i in chance
        ]
        if max(top) > 0.0:
            axis = chance[max(range(len(top)), key=lambda k: top[k])]
        return total + Interval(*part.rest) * mass, width, axis

    first = certifier.enclosed(certifier.root)
    value, width, axis = integral(first)
    waiting = [(-width, 0, first, value, axis)]
    count = 1
    while (
        -math.fsum(w for w, *_ in waiting) > goal and certifier.used < certifier.limit
    ):
        _, _, part, _, axis = heapq.heappop(waiting)
        low, high = part.box[axis]
        middle = 0.5 * (low + high)
        for pair in ((low, middle), (middle, high)):
            box = (*part.box[:axis], pair, *part.box[axis + 1 :])
            fresh = certifier.enclosed(box)
            value, width, turn = integral(fresh)
            count += 1
            heapq.heappush(waiting, (-width, count, fresh, value, turn))
    if any(math.isinf(w) for w, *_ in waiting):
        raise ArithmeticError("the model cannot be enclosed on some part of the space")
    left = certifier.outside
    tail = Interval(0.0)
    if limits is not None:
        tail = Interval(min(limits[0], 0.0), max(limits[1], 0.0)) * Interval(0.0, left)
    still = -math.fsum(w for w, *_ in waiting)
    return CertifiedBounds(
        lower=_down(math.fsum([*(v.lo for *_, v, _ in waiting), tail.lo])),
        upper=_up(math.fsum([*(v.hi for *_, v, _ in waiting), tail.hi])),
        outside=left,
        open=still,
        boxes=count,
        models=certifier.used,
        converged=still <= goal,
    )
