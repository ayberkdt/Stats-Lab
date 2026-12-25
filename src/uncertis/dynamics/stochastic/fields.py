"""Fields that obey a diffusion equation with noise in space and time.

``du = (kappa Laplace(u) - decay u) dt + dW`` describes the temperature of a rod with a
heat input that fluctuates everywhere and at all times. In the basis of the Laplace
operator the equation falls apart into processes of Ornstein and Uhlenbeck, one per
function. Their laws are known, so covariances and paths have no error in time, and the
functions that are left out have a variance with a bound.

This is not the same as an equation with random coefficients or a random force that does
not change with time. There every outcome is a smooth solution of an ordinary problem;
here every path is rough, and its size depends on the correlation in space.

References:
    [REF-DA-PRATO-ZABCZYK-2014], [REF-LORD-POWELL-SHARDLOW-2014].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.ode.ensemble import _numpy

__all__ = [
    "FieldLikelihood",
    "FieldNoise",
    "FieldPaths",
    "ReactionPaths",
    "StochasticField",
    "TruncatedValue",
    "simulate_reaction",
]

BOUNDARIES = ("zero", "insulated", "periodic")
Index = tuple[int, ...]


@dataclass(frozen=True)
class FieldNoise:
    """The noise of a field: white in time, and white or correlated in space.

    A function of the Laplace operator with the eigenvalue ``m`` receives noise with the
    variance ``strength^2 (1 + length^2 m)^(-smoothness)`` per unit of time.

    Args:
        strength: Size of the noise.
        length: Length over which the noise is correlated; only used if ``smoothness``
            is positive.
        smoothness: Zero for noise that is white in space. The paths become smoother
            with this number.

    References:
        [EQ-SPDE-MODE-001], [REF-LORD-POWELL-SHARDLOW-2014]. No other equation is
        evaluated.

    """

    strength: float
    length: float = 1.0
    smoothness: float = 0.0

    @_equation("EQ-SPDE-MODE-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        positive_real(self.strength, "strength")
        positive_real(self.length, "length")
        if not (math.isfinite(self.smoothness) and self.smoothness >= 0.0):
            raise ValueError("smoothness must not be negative")

    @_equation("EQ-SPDE-MODE-001")
    def rate(self, eigenvalue: float) -> float:
        """Return the variance per time of a function with a given eigenvalue.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        size = 1.0 + self.length**2 * eigenvalue
        return self.strength**2 * math.pow(size, -self.smoothness)


@dataclass(frozen=True)
class TruncatedValue:
    """A sum over the first functions, and what the others can add.

    Args:
        value: The sum.
        neglected: A bound of the absolute value of the rest.

    References:
        [EQ-SPDE-TAIL-001]. No other equation is evaluated.

    """

    value: float
    neglected: float


@dataclass(frozen=True)
class StochasticField:
    """The equation ``du = (kappa Laplace(u) - decay u) dt + dW`` on a box.

    Args:
        lengths: Lengths of the sides, one to three.
        conductivity: The number ``kappa``.
        noise: The noise ``W``.
        decay: Rate at which every value returns to zero.
        boundary: ``"zero"`` for a value of zero at the border, ``"insulated"`` for no
            flux through it, ``"periodic"`` for opposite sides that are the same.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-SPDE-MODE-001], [REF-DA-PRATO-ZABCZYK-2014]. No other equation is evaluated.

    """

    lengths: tuple[float, ...]
    conductivity: float
    noise: FieldNoise
    decay: float = 0.0
    boundary: str = "zero"

    @_equation("EQ-SPDE-MODE-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        object.__setattr__(self, "lengths", tuple(map(float, self.lengths)))
        if not 1 <= len(self.lengths) <= 3:
            raise ValueError("a field has one to three dimensions")
        for v in self.lengths:
            positive_real(v, "lengths")
        positive_real(self.conductivity, "conductivity")
        if not (math.isfinite(self.decay) and self.decay >= 0.0):
            raise ValueError("decay must not be negative")
        if self.boundary not in BOUNDARIES:
            raise ValueError(f"boundary must be one of {BOUNDARIES}")

    # -- What kind of object the solution is --------------------------------------

    @property
    @_equation("EQ-SPDE-REG-001")
    @_source("REF-DA-PRATO-ZABCZYK-2014", where=None, relation="background")
    def is_function(self) -> bool:
        """Return whether the field has values at points.

        With white noise this is only so in one dimension. In the plane the variance at
        a point is infinite, and a simulation on a grid shows numbers that grow without
        limit when the grid is refined.

        References:
            [EQ-SPDE-REG-001], [REF-DA-PRATO-ZABCZYK-2014]. No other equation is
            evaluated.

        """
        return self._room > 0.0

    @property
    @_equation("EQ-SPDE-REG-001")
    def _room(self) -> float:
        """Return how far the noise is from the one for which the variance diverges.

        References:
            [EQ-SPDE-REG-001]. No other equation is evaluated.

        """
        return self.noise.smoothness + 1.0 - 0.5 * len(self.lengths)

    @property
    @_equation("EQ-SPDE-REG-001")
    @_source("REF-DA-PRATO-ZABCZYK-2014", where=None, relation="background")
    def regularity(self) -> tuple[float, float]:
        """Return the exponents of Hoelder in space and in time.

        Differences over a distance ``h`` have the size ``h^a`` for every ``a`` below
        the first number, and differences over a time ``t`` the size ``t^b`` for every
        ``b`` below the second one.

        References:
            [EQ-SPDE-REG-001], [REF-DA-PRATO-ZABCZYK-2014]. No other equation is
            evaluated.

        """
        self._need_values()
        return min(1.0, self._room), min(0.5, 0.5 * self._room)

    @_equation("EQ-SPDE-REG-001")
    def _need_values(self) -> None:
        """Refuse questions about points if the field has no values there.

        References:
            [EQ-SPDE-REG-001]. No other equation is evaluated.

        """
        if not self.is_function:
            least = 0.5 * len(self.lengths) - 1.0
            raise ValueError(
                "the variance at a point is infinite; the smoothness of the noise must "
                f"be above {least:g}"
            )

    # -- Functions of the Laplace operator ----------------------------------------

    @_equation("EQ-SPDE-MODE-001")
    def _turns(self, side: int, k: int) -> float:
        """Return how fast a function on one axis turns, in radians per length.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        step = math.pi / self.lengths[side]
        if self.boundary == "periodic":
            return 2.0 * step * ((k + 1) // 2)
        return step * (k + 1 if self.boundary == "zero" else k)

    @_equation("EQ-SPDE-MODE-001")
    def _wave(self, side: int, k: int, x: float) -> float:
        """Return the value of a normalized function on one axis.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        length = self.lengths[side]
        turn = self._turns(side, k) * x
        if not self._turns(side, k):
            return 1.0 / math.sqrt(length)
        odd = self.boundary == "zero" or (self.boundary == "periodic" and k % 2 == 0)
        return math.sqrt(2.0 / length) * (math.sin(turn) if odd else math.cos(turn))

    @_equation("EQ-SPDE-MODE-001")
    def _indices(self, modes: int) -> Iterator[Index]:
        """Return the places of all functions that are kept.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        return itertools.product(range(modes), repeat=len(self.lengths))

    @_equation("EQ-SPDE-MODE-001")
    def _spectrum(self, modes: int) -> list[tuple[float, float]]:
        """Return the rate of return and the noise of every function that is kept.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        integer_at_least(modes, "modes", minimum=2)
        if self.boundary == "periodic" and modes % 2 == 0:
            raise ValueError("a periodic field needs an odd number of functions")
        found = []
        for index in self._indices(modes):
            m = math.fsum(self._turns(i, k) ** 2 for i, k in enumerate(index))
            found.append((self.conductivity * m + self.decay, self.noise.rate(m)))
        return found

    @_equation("EQ-SPDE-MODE-001")
    def _shape(self, point: Sequence[float], modes: int) -> list[float]:
        """Return the values of all functions at a point.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        place = [float(v) for v in point]
        if len(place) != len(self.lengths) or any(
            not 0.0 <= v <= size for v, size in zip(place, self.lengths, strict=True)
        ):
            raise ValueError("a point needs one coordinate per side, inside of the box")
        lines = [
            [self._wave(i, k, v) for k in range(modes)] for i, v in enumerate(place)
        ]
        return [math.prod(row) for row in itertools.product(*lines)]

    @_equation("EQ-SPDE-TAIL-001")
    def _rest(self, modes: int) -> float:
        """Return a bound of ``sum q/(2 a)`` over all functions that are left out.

        The noise falls at least like ``(length^2 m)^(-r)`` for every ``r`` up to its
        smoothness, and the bound may use the best one.

        References:
            [EQ-SPDE-TAIL-001]. No other equation is evaluated.

        """
        least, most = 0.5 * len(self.lengths) - 1.0, self.noise.smoothness
        powers = [least + (most - least) * k / 4.0 for k in range(1, 5)]
        if least < 0.0:
            powers.append(0.0)
        return min(self._beyond(modes, r) for r in powers if r >= 0.0)

    @_equation("EQ-SPDE-TAIL-001")
    def _beyond(self, modes: int, power: float) -> float:
        """Return the bound of the rest for one power of the eigenvalue.

        The terms fall with every number of waves, so a sum is at most an integral. In a
        direction with too many waves the others may have any number, also none.

        References:
            [EQ-SPDE-TAIL-001]. No other equation is evaluated.

        """
        sides = range(len(self.lengths))
        factor = self.noise.strength**2 / (2.0 * self.conductivity)
        factor *= math.pow(self.noise.length, -2.0 * power)
        twice = 2.0 if self.boundary == "periodic" else 1.0
        steps = [twice * math.pi / size for size in self.lengths]
        total = 0.0
        for i in sides:
            edge = self._turns(i, modes - 1)
            others = [j for j in sides if j != i]
            for count in range(len(others) + 1):
                if self.boundary == "zero" and count < len(others):
                    continue
                for chosen in itertools.combinations(others, count):
                    # The integral of ``|x|^(-2 (r + 1))`` beyond the edge.
                    left = 2.0 * power + 1.0 - count
                    part = math.pow(edge, -left) / left
                    part *= math.gamma(power + 1.0 - 0.5 * count)
                    part *= (0.5 * math.sqrt(math.pi)) ** count
                    part /= math.gamma(power + 1.0)
                    part *= twice ** (count + 1)
                    part /= steps[i] * math.prod(steps[j] for j in chosen)
                    total += part
        return factor * total * (1.0 + 1e-12)

    # -- Laws -----------------------------------------------------------------------

    @_equation("EQ-SPDE-MODE-001")
    @_equation("EQ-SPDE-TAIL-001")
    def covariance(
        self,
        first: Sequence[float],
        second: Sequence[float],
        *,
        lag: float = 0.0,
        time: float | None = None,
        modes: int = 64,
    ) -> TruncatedValue:
        """Return the covariance of the field at two points.

        Args:
            first: A point.
            second: Another point, at a time that is later by ``lag``.
            lag: The difference of both times.
            time: Time since the field was at rest with the value zero everywhere;
                without it the law after a long time.
            modes: Number of functions per side that are summed up.

        Raises:
            ValueError: If the field has no values at points, or no law after a long
                time.

        References:
            [EQ-SPDE-MODE-001], [EQ-SPDE-TAIL-001]. No other equation is evaluated.

        """
        self._need_values()
        if not (math.isfinite(lag) and lag >= 0.0):
            raise ValueError("lag must not be negative")
        spectrum = self._spectrum(modes)
        terms = [
            _variance(a, q, time) * math.exp(-a * lag) * u * v
            for (a, q), u, v in zip(
                spectrum,
                self._shape(first, modes),
                self._shape(second, modes),
                strict=True,
            )
        ]
        height = math.prod(2.0 / size for size in self.lengths)
        blur = 4.0 * 2.0**-52 * math.fsum(map(abs, terms))
        return TruncatedValue(math.fsum(terms), height * self._rest(modes) + blur)

    @_equation("EQ-SPDE-MODE-001")
    @_equation("EQ-SPDE-TAIL-001")
    def mean_square(
        self, *, time: float | None = None, modes: int = 64
    ) -> TruncatedValue:
        """Return the mean of the integral of ``u^2`` over the box.

        References:
            [EQ-SPDE-MODE-001], [EQ-SPDE-TAIL-001]. No other equation is evaluated.

        """
        self._need_values()
        terms = [_variance(a, q, time) for a, q in self._spectrum(modes)]
        return TruncatedValue(math.fsum(terms), self._rest(modes) * (1.0 + 1e-12))

    # -- Paths ------------------------------------------------------------------------

    @_equation("EQ-SPDE-MODE-001")
    def simulate(
        self,
        times: Sequence[float],
        *,
        modes: int = 64,
        paths: int = 1,
        initial: Callable[[Sequence[float]], float] | None = None,
        seed: int | RandomStream | None = None,
    ) -> FieldPaths:
        """Return paths of the first functions, without an error in time.

        Args:
            times: Times to record, not negative and increasing.
            modes: Number of functions per side.
            paths: Number of paths.
            initial: The field at the time zero, a function of a point; zero everywhere
                by default.
            seed: Seed or stream.

        Raises:
            ImportError: If NumPy is not installed.
            ValueError: If the times are not increasing.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        np = _numpy()
        moments = [float(t) for t in times]
        finite_entries(moments, "times")
        gaps = [b - a for a, b in itertools.pairwise([0.0, *moments])]
        if not moments or min(gaps) < 0.0 or min(gaps[1:], default=1.0) <= 0.0:
            raise ValueError("times must increase and not be negative")
        size = integer_at_least(paths, "paths")
        a, q = (np.array(v) for v in zip(*self._spectrum(modes), strict=True))
        draw = np.random.default_rng(resolve_stream(seed).child("field").integer_seed())
        grid = _Grid(self, modes, 2 * modes + 1)
        start = np.zeros(len(a)) if initial is None else grid.projected(initial)
        state = np.tile(start, (size, 1))
        found = []
        for gap in gaps:
            spread = np.sqrt([_variance(r, v, gap) for r, v in zip(a, q, strict=True)])
            state = np.exp(-a * gap) * state + spread * draw.normal(size=state.shape)
            found.append(state)
        return FieldPaths(self, tuple(moments), modes, np.stack(found, axis=1))

    # -- Data --------------------------------------------------------------------------

    @_equation("EQ-SPDE-LIK-001")
    def log_likelihood(
        self,
        positions: Sequence[Sequence[float]],
        times: Sequence[float],
        values: Sequence[Sequence[float | None]],
        deviation: float,
        *,
        modes: int = 32,
        at_rest: bool = False,
    ) -> FieldLikelihood:
        """Return how likely noisy readings of sensors are under this equation.

        A Kalman filter follows all functions at once. It has no error in time, so the
        readings may be far apart. The functions that are left out change quickly; their
        variance is added to that of the readings.

        Args:
            positions: The point of every sensor.
            times: Increasing times of the readings.
            values: For every time one reading per sensor, ``None`` for a missing one.
            deviation: Standard deviation of the errors of the readings.
            modes: Number of functions per side.
            at_rest: Whether the field was zero everywhere at the time zero. Otherwise
                it has the law after a long time when the readings start.

        Raises:
            ValueError: If a shape does not fit, or the field has no law after a long
                time.

        References:
            [EQ-SPDE-LIK-001]. No other equation is evaluated.

        """
        self._need_values()
        noise = positive_real(deviation, "deviation") ** 2
        moments = [float(t) for t in times]
        finite_entries(moments, "times")
        if any(b <= a for a, b in itertools.pairwise(moments)) or len(values) != len(
            moments
        ):
            raise ValueError("times must increase, with one row of values each")
        rows = [self._shape(p, modes) for p in positions]
        if any(len(line) != len(rows) for line in values):
            raise ValueError("every row of values needs one entry per sensor")
        finite_entries([tuple(line) for line in values], "values")
        spectrum = self._spectrum(modes)
        n = len(spectrum)
        wide = 3 * modes if self.boundary == "periodic" else 4 * modes
        extra = []
        for p in positions:
            some = self.covariance(p, p, modes=wide).value
            extra.append(max(some - self.covariance(p, p, modes=modes).value, 0.0))
        law = [0.0 if at_rest else _variance(a, q, None) for a, q in spectrum]
        mean = [0.0] * n
        cover = [[law[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
        before, terms, scores = 0.0 if at_rest else moments[0], [], []
        for moment, line in zip(moments, values, strict=True):
            gap = moment - before
            before = moment
            if gap > 0.0:
                fade = [math.exp(-a * gap) for a, _ in spectrum]
                mean = [f * v for f, v in zip(fade, mean, strict=True)]
                for i, row in enumerate(cover):
                    here = fade[i]
                    cover[i] = [here * f * v for f, v in zip(fade, row, strict=True)]
                    cover[i][i] += _variance(*spectrum[i], gap)
            for shape, reading, more in zip(rows, line, extra, strict=True):
                if reading is None:
                    continue
                pulled = [
                    math.fsum(v * w for v, w in zip(row, shape, strict=True))
                    for row in cover
                ]
                whole = noise + more
                whole += math.fsum(v * w for v, w in zip(pulled, shape, strict=True))
                miss = reading - math.fsum(
                    v * w for v, w in zip(mean, shape, strict=True)
                )
                terms.append(math.log(2.0 * math.pi * whole) + miss * miss / whole)
                scores.append(miss / math.sqrt(whole))
                mean = [v + p * miss / whole for v, p in zip(mean, pulled, strict=True)]
                for i, row in enumerate(cover):
                    share = pulled[i] / whole
                    cover[i] = [v - share * p for v, p in zip(row, pulled, strict=True)]
        return FieldLikelihood(
            -0.5 * math.fsum(terms), tuple(scores), max(extra) / noise if extra else 0.0
        )


@_equation("EQ-SPDE-MODE-001")
def _variance(rate: float, noise: float, time: float | None) -> float:
    """Return the variance of a process that returns to zero, some time after a start.

    References:
        [EQ-SPDE-MODE-001]. No other equation is evaluated.

    """
    if time is None:
        if rate <= 0.0:
            raise ValueError(
                "the mean of an insulated or periodic field without decay wanders off; "
                "it has no law after a long time"
            )
        return noise / (2.0 * rate)
    if not time >= 0.0:
        raise ValueError("time must not be negative")
    if rate * time < 1e-300:
        return noise * time
    return noise * -math.expm1(-2.0 * rate * time) / (2.0 * rate)


@dataclass(frozen=True)
class FieldLikelihood:
    """How likely readings are under an equation.

    Args:
        value: Logarithm of the density of all readings.
        scores: Every reading minus its forecast, divided by the standard deviation of
            the difference. Under the right equation they are independent and normal.
        unresolved: Largest variance of the functions that were left out, divided by
            that of the errors of the readings. It should be small.

    References:
        [EQ-SPDE-LIK-001]. No other equation is evaluated.

    """

    value: float
    scores: tuple[float, ...]
    unresolved: float


@dataclass(frozen=True)
class FieldPaths:
    """Paths of a field.

    Args:
        equation: The equation.
        times: The recorded times.
        modes: Number of functions per side.
        coefficients: Array with the shape ``(paths, times, functions)``.

    References:
        [EQ-SPDE-MODE-001]. No other equation is evaluated.

    """

    equation: StochasticField
    times: tuple[float, ...]
    modes: int
    coefficients: Any = field(repr=False)

    @_equation("EQ-SPDE-MODE-001")
    def at(self, points: Sequence[Sequence[float]]) -> Any:
        """Return the values at some points, shape ``(paths, times, points)``.

        References:
            [EQ-SPDE-MODE-001]. No other equation is evaluated.

        """
        np = _numpy()
        self.equation._need_values()
        shapes = np.array([self.equation._shape(p, self.modes) for p in points])
        return self.coefficients @ shapes.T


class _Grid:
    """Sums that turn values on a grid into coefficients and back.

    The grid is so fine that products of functions are integrated without an error as
    long as their waves together do not exceed twice the number of points.

    References:
        [EQ-SPDE-EXP-001]. No other equation is evaluated.

    """

    @_equation("EQ-SPDE-EXP-001")
    def __init__(self, equation: StochasticField, modes: int, points: int) -> None:
        """Choose the points for the boundary and tabulate all functions.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        np = _numpy()
        self.shape = (modes,) * len(equation.lengths)
        self.lines, self.places, self.weight = [], [], 1.0
        for side, length in enumerate(equation.lengths):
            if equation.boundary == "zero":
                step = length / (points + 1)
                places = [step * (j + 1) for j in range(points)]
            elif equation.boundary == "insulated":
                step = length / points
                places = [step * (j + 0.5) for j in range(points)]
            else:
                step = length / points
                places = [step * j for j in range(points)]
            self.weight *= step
            self.places.append(places)
            self.lines.append(
                np.array(
                    [[equation._wave(side, k, x) for x in places] for k in range(modes)]
                )
            )

    @_equation("EQ-SPDE-EXP-001")
    def values(self, coefficients: Any) -> Any:
        """Return the values on the grid, one array per path.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        return self._turned(coefficients.reshape((-1, *self.shape)), self.lines)

    @_equation("EQ-SPDE-EXP-001")
    def coefficients(self, values: Any) -> Any:
        """Return the coefficients of values on the grid, one row per path.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        found = self._turned(values, [line.T for line in self.lines]) * self.weight
        return found.reshape(len(values), -1)

    @staticmethod
    @_equation("EQ-SPDE-EXP-001")
    def _turned(values: Any, lines: Sequence[Any]) -> Any:
        """Multiply every axis but the first one by a matrix.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        np = _numpy()
        for axis, line in enumerate(lines, 1):
            values = np.moveaxis(np.tensordot(values, line, axes=(axis, 0)), -1, axis)
        return values

    @_equation("EQ-SPDE-EXP-001")
    def projected(self, function: Callable[[Sequence[float]], float]) -> Any:
        """Return the coefficients of a function of a point.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        np = _numpy()
        table = [float(function(x)) for x in itertools.product(*self.places)]
        finite_entries(table, "the values of the function")
        sizes = [len(p) for p in self.places]
        return self.coefficients(np.array(table).reshape((1, *sizes)))[0]


@dataclass(frozen=True)
class ReactionPaths:
    """Final states of a field with a reaction, for two lengths of the time step.

    Args:
        equation: The linear part of the equation.
        duration: Length of the time span.
        steps: Number of time steps.
        modes: Number of functions per side.
        final: Array with the shape ``(paths, functions)``.
        coarse: The same paths with half of the steps.

    References:
        [EQ-SPDE-EXP-001]. No other equation is evaluated.

    """

    equation: StochasticField
    duration: float
    steps: int
    modes: int
    final: Any = field(repr=False)
    coarse: Any = field(repr=False)

    @property
    @_equation("EQ-SPDE-EXP-001")
    def step_error(self) -> float:
        """Return the root mean square distance of both solutions.

        For a scheme of the order one it is close to the error of the finer one.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        np = _numpy()
        return float(np.sqrt(np.mean(np.sum((self.final - self.coarse) ** 2, axis=1))))

    @_equation("EQ-SPDE-EXP-001")
    def at(self, points: Sequence[Sequence[float]]) -> tuple[Any, Any]:
        """Return the final values of both solutions, shape ``(paths, points)``.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        np = _numpy()
        self.equation._need_values()
        shapes = np.array([self.equation._shape(p, self.modes) for p in points])
        return self.final @ shapes.T, self.coarse @ shapes.T


@_equation("EQ-SPDE-EXP-001")
@_source("REF-JENTZEN-KLOEDEN-2009", where=None, relation="background")
def simulate_reaction(
    equation: StochasticField,
    reaction: Callable[[Any], Any],
    duration: float,
    *,
    steps: int,
    modes: int = 32,
    paths: int = 100,
    initial: Callable[[Sequence[float]], float] | None = None,
    intensity: Callable[[Any], Any] | None = None,
    seed: int | RandomStream | None = None,
) -> ReactionPaths:
    """Return paths of ``du = (kappa Laplace(u) - decay u + f(u)) dt + g(u) dW``.

    The linear part and noise without ``g`` are integrated exactly, so the time step
    only has to follow the reaction. Every path is computed a second time with half of
    the steps and the same noise. The difference shows the error of the time step, and
    is what a multilevel Monte Carlo method needs.

    Args:
        equation: The linear part with its noise.
        reaction: The function ``f``, for arrays of values.
        duration: Length of the time span.
        steps: Number of steps, an even number.
        modes: Number of functions per side.
        paths: Number of paths.
        initial: The field at the start; zero by default.
        intensity: The function ``g``, for arrays; one by default. The calculus is that
            of Ito. The order of the error in time falls from one to at most one half,
            and to one quarter for noise that is white in space.
        seed: Seed or stream.

    Raises:
        ImportError: If NumPy is not installed.
        ArithmeticError: If a path grows without limit.

    References:
        [EQ-SPDE-EXP-001], [REF-JENTZEN-KLOEDEN-2009]. No other equation is evaluated.

    """
    np = _numpy()
    span = positive_real(duration, "duration")
    count = integer_at_least(steps, "steps", minimum=2)
    if count % 2:
        raise ValueError("steps must be even")
    size = integer_at_least(paths, "paths")
    equation._need_values()
    spectrum = equation._spectrum(modes)
    grid = _Grid(equation, modes, 2 * modes + 1)
    start = 0.0 if initial is None else grid.projected(initial)
    fine = np.zeros((size, len(spectrum))) + start
    coarse = fine.copy()
    draw = np.random.default_rng(resolve_stream(seed).child("reaction").integer_seed())
    h = span / count
    small = _Exponential(spectrum, h, intensity is None)
    large = _Exponential(spectrum, 2.0 * h, intensity is None)

    @_equation("EQ-SPDE-EXP-001")
    def advance(state: Any, rule: _Exponential, noise: Any) -> Any:
        """Return the state after a step.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        values = grid.values(state)
        pushed = grid.coefficients(reaction(values))
        if intensity is not None:
            shaken = intensity(values) * grid.values(noise)
            noise = rule.fade * grid.coefficients(shaken)
        return rule.fade * state + rule.share * pushed + noise

    for _ in range(count // 2):
        first, second = (small.spread * draw.normal(size=fine.shape) for _ in range(2))
        fine = advance(advance(fine, small, first), small, second)
        both = first * (small.fade if intensity is None else 1.0) + second
        coarse = advance(coarse, large, both)
        if not (np.isfinite(fine).all() and np.isfinite(coarse).all()):
            raise ArithmeticError("a path grows without limit; use more steps")
    return ReactionPaths(equation, span, count, modes, fine, coarse)


class _Exponential:
    """The numbers of a step that is exact for the linear part.

    References:
        [EQ-SPDE-EXP-001]. No other equation is evaluated.

    """

    @_equation("EQ-SPDE-EXP-001")
    def __init__(
        self, spectrum: Sequence[tuple[float, float]], h: float, exact: bool
    ) -> None:
        """Compute the factors for the state, for the reaction and for the noise.

        References:
            [EQ-SPDE-EXP-001]. No other equation is evaluated.

        """
        np = _numpy()
        self.fade = np.array([math.exp(-a * h) for a, _ in spectrum])
        self.share = np.array(
            [-math.expm1(-a * h) / a if a * h > 1e-300 else h for a, _ in spectrum]
        )
        self.spread = np.sqrt(
            [_variance(a, q, h) if exact else q * h for a, q in spectrum]
        )
