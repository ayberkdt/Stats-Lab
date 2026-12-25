"""Effective properties of periodic media between two proved kinds of bounds.

A composite conducts heat like a homogeneous material if one looks from far enough. Its
conductivity is neither the mean value nor the harmonic mean of the parts; it follows
from an equation on one period. Every guess of the temperature gives an upper bound of
it, and every guess of the heat flux that loses nothing gives a lower bound
([EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002]). Here both guesses are computed on a grid,
and their energies are integrated exactly. The result is a pair of matrices with the
true one between them, whatever the grid and the accuracy of the solver.

The same equation gives the electric conductivity, the permeability of a porous medium,
the shear stiffness of a fibre composite along the fibres, and the diffusion of a
particle in a periodic potential.

Main entry points:
    ``effective_property``: bounds for a function or for a picture of the medium.
    ``EffectiveProperty``: the result.

Assumptions:
    A positive scalar coefficient with one to three variables, periodic in each of them.
    Functions are written with operators and ``admath``; kinks are allowed, jumps must
    be given as a picture.

Common pitfalls:
    - The bounds are for the medium as it was given. A picture with coarse pixels is a
      different medium than the smooth one.
    - One period of a random medium is one sample. Its bounds say nothing about the
      scatter between samples.
    - Corners at which materials with very different values meet need fine grids; the
      gap of the bounds shows it.

References:
    [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002], [EQ-PDE-PERIOD-003],
    [EQ-PDE-PERIOD-004], [REF-PAVLIOTIS-STUART-2008], [REF-LIFSON-JACKSON-1962].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from operator import itemgetter, mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.linalg import Matrix, inverse_spd, matmul, transpose
from uncertis.numerics.transforms import plan_fft
from uncertis.numerics.verified import Interval, compiled_enclosure

__all__ = ["EffectiveProperty", "effective_property"]

Function = Callable[[Sequence[Any]], Any]
Terms = list[tuple[tuple[int, ...], list[float]]]
#: Relative room for the rounding of the sums and of the small matrices.
_ROOM = 1e-12


@dataclass(frozen=True)
class EffectiveProperty:
    """Two matrices with the effective property between them.

    For every direction ``e`` the number ``e' A e`` lies between ``e' L e`` and
    ``e' U e``.

    Attributes:
        lower: The matrix ``L``.
        upper: The matrix ``U``.
        mean: Bounds of the mean value of the coefficient, the simplest upper bound.
        harmonic: Bounds of the harmonic mean, the simplest lower bound.
        cells: Number of cells in every direction.
        iterations: Iterations of the solver for all directions together.
        potentials: For every direction the periodic part of the potential at the
            corners of the cells, the last index running fastest.

    References:
        [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002].

    """

    lower: Matrix
    upper: Matrix
    mean: tuple[float, float]
    harmonic: tuple[float, float]
    cells: tuple[int, ...]
    iterations: int
    potentials: tuple[tuple[float, ...], ...] = field(repr=False)

    @_equation("EQ-PDE-PERIOD-001")
    def along(self, direction: Sequence[float]) -> tuple[float, float]:
        """Return both bounds for a direction.

        Raises:
            ValueError: If the direction has the wrong length or is zero.

        References:
            [EQ-PDE-PERIOD-001]. Quadratic forms for a vector of length one.

        """
        e = [float(v) for v in direction]
        size = math.fsum(v * v for v in e)
        if len(e) != len(self.lower) or not 0.0 < size < math.inf:
            raise ValueError("a direction needs one entry per variable, not all zero")
        low, high = (
            math.fsum(
                a * v * b
                for a, row in zip(e, m, strict=True)
                for v, b in zip(row, e, strict=True)
            )
            / size
            for m in (self.lower, self.upper)
        )
        return low * (1.0 - _ROOM), high * (1.0 + _ROOM)

    @property
    @_equation("EQ-PDE-PERIOD-001")
    def gap(self) -> float:
        """Return the largest relative distance of both bounds over the axes.

        References:
            [EQ-PDE-PERIOD-001]. Differences divided by the upper bound.

        """
        d = len(self.lower)
        pairs = [self.along([float(i == j) for i in range(d)]) for j in range(d)]
        return max((high - low) / high for low, high in pairs)

    @_equation("EQ-PDE-PERIOD-004")
    @_source("REF-LIFSON-JACKSON-1962", where=None, relation="background")
    @_source("REF-PAVLIOTIS-STUART-2008", where=None, relation="background")
    def per_mean(self) -> EffectiveProperty:
        """Return the bounds divided by the mean value of the coefficient.

        For the coefficient ``exp(-V)`` this is the diffusion over long times of a
        particle in the periodic potential ``V``, relative to that without a potential:
        ``dX = -D grad V dt + sqrt(2 D) dW`` spreads like ``D`` times the result.

        References:
            [EQ-PDE-PERIOD-004], [REF-LIFSON-JACKSON-1962],
            [REF-PAVLIOTIS-STUART-2008].

        """
        low, high = self.mean
        if low <= 0.0:
            raise ValueError(
                "the mean value is not known to be positive; use more cells"
            )
        return replace(
            self,
            lower=tuple(tuple(v / high for v in row) for row in self.lower),
            upper=tuple(tuple(v / low for v in row) for row in self.upper),
            mean=(low / high, high / low),
            harmonic=(self.harmonic[0] / high, self.harmonic[1] / low),
        )


class _Torus:
    """Cells of a period with their neighbours and a fast solver for equal cells.

    References:
        [EQ-PDE-PERIOD-003].

    """

    @_equation("EQ-PDE-PERIOD-003")
    def __init__(self, shape: tuple[int, ...], period: tuple[float, ...]) -> None:
        """Prepare neighbours and the eigenvalues of the mean operator.

        References:
            [EQ-PDE-PERIOD-003]. ``sum (2 - 2 cos(2 pi k/n)) / h^2``.

        """
        self.shape = shape
        self.h = [p / n for p, n in zip(period, shape, strict=True)]
        places = list(itertools.product(*map(range, shape)))
        self.size = len(places)
        steps = [math.prod(shape[j + 1 :]) for j in range(len(shape))]
        self.next, self.last = (
            [
                self._pick(
                    [k + ((p[j] + way) % n - p[j]) * step for k, p in enumerate(places)]
                )
                for j, (n, step) in enumerate(zip(shape, steps, strict=True))
            ]
            for way in (1, -1)
        )
        waves = [
            [(2.0 - 2.0 * math.cos(2.0 * math.pi * k / n)) / h**2 for k in range(n)]
            for n, h in zip(shape, self.h, strict=True)
        ]
        symbol = [
            math.fsum(w[k] for w, k in zip(waves, p, strict=True)) for p in places
        ]
        self.inverse = [0.0 if s == 0.0 else 1.0 / s for s in symbol]
        self.plans = [plan_fft(n) for n in shape]

    @staticmethod
    @_equation("EQ-PDE-PERIOD-003")
    def _pick(index: Sequence[int]) -> Callable[[Sequence[Any]], tuple[Any, ...]]:
        """Return a function that takes entries of a sequence by their numbers.

        References:
            [EQ-PDE-PERIOD-003]. No equation is evaluated.

        """
        if len(index) == 1:
            return lambda values: (values[index[0]],)
        return itemgetter(*index)

    @_equation("EQ-PDE-PERIOD-003")
    def smooth(
        self, first: Sequence[float], second: Sequence[float]
    ) -> tuple[list[float], list[float]]:
        """Solve the equation for equal cells for two right-hand sides at once.

        References:
            [EQ-PDE-PERIOD-003]. The operator is real, so both sides are the parts of
            one complex vector.

        """
        data: Sequence[complex] = list(map(complex, first, second))
        data = self._transformed(data, back=False)
        data = [v * s for v, s in zip(data, self.inverse, strict=True)]
        data = self._transformed(data, back=True)
        return [v.real for v in data], [v.imag for v in data]

    @_equation("EQ-PDE-PERIOD-003")
    def _transformed(self, data: Sequence[complex], *, back: bool) -> list[complex]:
        """Return the Fourier transform over all directions.

        References:
            [EQ-PDE-PERIOD-003]. One direction after the other; the last index comes
            first each time.

        """
        values = list(data)
        for plan in reversed(self.plans):
            n = plan.length
            run = plan.ifft if back else plan.fft
            rows = [run(values[k : k + n]) for k in range(0, len(values), n)]
            values = [row[k] for k in range(n) for row in rows]
        return values

    @_equation("EQ-PDE-PERIOD-003")
    def slopes(self, p: Sequence[float]) -> list[list[float]]:
        """Return the differences to the next cells, divided by the distance.

        References:
            [EQ-PDE-PERIOD-003]. One list for every direction.

        """
        return [
            [(b - a) / h for a, b in zip(p, ahead(p), strict=True)]
            for ahead, h in zip(self.next, self.h, strict=True)
        ]

    @_equation("EQ-PDE-PERIOD-003")
    def losses(self, flux: Sequence[Sequence[float]]) -> list[float]:
        """Return what leaves every cell through its sides, with the sign changed.

        References:
            [EQ-PDE-PERIOD-003]. The transposed differences.

        """
        total = [0.0] * self.size
        for f, back, h in zip(flux, self.last, self.h, strict=True):
            total = [t + (b - a) / h for t, a, b in zip(total, f, back(f), strict=True)]
        return total

    @_equation("EQ-PDE-PERIOD-003")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solved(
        self, weights: Sequence[Sequence[float]], drives: Sequence[int], accuracy: float
    ) -> tuple[list[list[float]], int]:
        """Solve ``D' T (D p + e) = 0`` for the unit vectors of some directions.

        Two directions run together because their smoothing costs the same as that of
        one. The accuracy decides only how near the bounds are to the best ones.

        References:
            [EQ-PDE-PERIOD-003], [REF-GOLUB-VANLOAN-2013]. Conjugate gradients with the
            solver for equal cells.

        """
        zero = [0.0] * self.size
        found: list[list[float]] = []
        total = 0
        for start in range(0, len(drives), 2):
            pair = drives[start : start + 2]
            rests = [
                self.losses([w if i == j else zero for i, w in enumerate(weights)])
                for j in pair
            ]
            rests = [[-v for v in r] for r in rests]
            values = [zero[:] for _ in pair]
            steps = [zero[:] for _ in pair]
            old = [0.0] * len(pair)
            goals: list[float] = []
            active = [True] * len(pair)
            while any(active) and total < 20 * self.size:
                total += 1
                smooth = self.smooth(rests[0], rests[-1])[: len(pair)]
                sizes = [
                    math.fsum(map(mul, r, z))
                    for r, z in zip(rests, smooth, strict=True)
                ]
                if not goals:
                    goals = [accuracy**2 * s for s in sizes]
                for k, (size, goal) in enumerate(zip(sizes, goals, strict=True)):
                    active[k] = active[k] and size > goal
                    if not active[k]:
                        continue
                    share = size / old[k] if old[k] else 0.0
                    p = [
                        z + share * v for z, v in zip(smooth[k], steps[k], strict=True)
                    ]
                    flux = [
                        list(map(mul, w, s))
                        for w, s in zip(weights, self.slopes(p), strict=True)
                    ]
                    image = self.losses(flux)
                    length = size / math.fsum(map(mul, p, image))
                    values[k] = [
                        v + length * s for v, s in zip(values[k], p, strict=True)
                    ]
                    rests[k] = [
                        r - length * s for r, s in zip(rests[k], image, strict=True)
                    ]
                    steps[k], old[k] = p, size
            found += values
        return found, total


@dataclass(frozen=True)
class _Pieces:
    """Planes with a radius around a coefficient, one for every cell.

    The coefficient differs from ``center + slope . (x - middle)`` by at most
    ``radius``.

    References:
        [EQ-PDE-PERIOD-002].

    """

    center: list[float]
    slopes: list[list[float]]
    radius: list[float]

    @_equation("EQ-PDE-PERIOD-002")
    def mean(self) -> tuple[float, float]:
        """Return bounds of the mean value.

        References:
            [EQ-PDE-PERIOD-002]. The slopes have the mean value zero.

        """
        n = len(self.center)
        middle, rest = math.fsum(self.center) / n, math.fsum(self.radius) / n
        return (middle - rest) * (1.0 - _ROOM), (middle + rest) * (1.0 + _ROOM)


@_equation("EQ-PDE-PERIOD-002")
@_source("REF-MOORE-KEARFOTT-CLOUD-2009", where=None, relation="background")
def _pieces(function: Function, torus: _Torus) -> _Pieces:
    """Enclose a function on every cell by a plane and a radius.

    Raises:
        ValueError: If the function has no finite slopes on a cell.

    References:
        [EQ-PDE-PERIOD-002], [REF-MOORE-KEARFOTT-CLOUD-2009]. The second derivatives
        are enclosed; for a function with kinks the slopes.

    """
    d = len(torus.shape)
    program = trace_program(function, d)
    gradient = program.gradient()
    graph = gradient.graph
    kinks = any(graph.names[k] == "sign" for k in graph.live(gradient.outputs))
    value, slope = compiled_enclosure(program), compiled_enclosure(gradient)
    second = None if kinks else compiled_enclosure(gradient.jacobian())
    halves = [0.5 * h for h in torus.h]
    center: list[float] = []
    slopes: list[list[float]] = [[] for _ in range(d)]
    radius: list[float] = []
    for place in itertools.product(*map(range, torus.shape)):
        cell = [
            Interval((Interval(k) * h).lo, (Interval(k + 1) * h).hi)
            for k, h in zip(place, torus.h, strict=True)
        ]
        middle = [Interval(v.midpoint) for v in cell]
        try:
            c = value(middle)[0]
            g = slope(middle if second else cell)
            rest = c.width
            if second is not None:
                bends = [v.magnitude for v in second(cell)]
                rest += 0.5 * math.fsum(
                    bends[d * i + j] * halves[i] * halves[j]
                    for i in range(d)
                    for j in range(d)
                )
        except (ArithmeticError, ValueError) as error:
            raise ValueError(
                "the coefficient needs finite slopes on every cell; give a medium with "
                "jumps as a picture"
            ) from error
        rest += math.fsum(
            (v - v.midpoint).magnitude * h for v, h in zip(g, halves, strict=True)
        )
        center.append(c.midpoint)
        radius.append(rest * (1.0 + _ROOM))
        for one, v in zip(slopes, g, strict=True):
            one.append(v.midpoint)
    if not all(map(math.isfinite, itertools.chain(center, radius, *slopes))):
        raise ValueError("the coefficient must be finite on the whole period")
    return _Pieces(center, slopes, radius)


@_equation("EQ-PDE-PERIOD-001")
@_equation("EQ-PDE-PERIOD-002")
@_equation("EQ-PDE-PERIOD-003")
@_source("REF-PAVLIOTIS-STUART-2008", where=None, relation="background")
def effective_property(
    coefficient: Function | Sequence[Any],
    cells: int | Sequence[int] | None = None,
    *,
    period: Sequence[float] | None = None,
    accuracy: float = 1e-5,
) -> EffectiveProperty:
    """Return bounds of the effective property of a periodic medium.

    Args:
        coefficient: A positive function of the position, or a picture: numbers in
            nested sequences, one for every pixel of a period.
        cells: Number of cells in every direction; 64 by default. For a picture it is
            the number of cells per pixel in every direction; one by default.
        period: Lengths of the period; one by default. Its number of entries is the
            number of variables of a function, two by default.
        accuracy: Relative accuracy of the solver. The bounds hold for every accuracy;
            a smaller one brings them nearer to the best bounds of the grid.

    Raises:
        ValueError: If the coefficient is not positive, not smooth enough or not
            regular, or if a setting is out of range.

    Equation:
        [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002], [EQ-PDE-PERIOD-003].

    References:
        [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002], [EQ-PDE-PERIOD-003],
        [REF-PAVLIOTIS-STUART-2008].

    """
    positive_real(accuracy, "accuracy")
    if callable(coefficient):
        lengths = _lengths(period, 2 if period is None else len(period))
        shape = _counts(64 if cells is None else cells, len(lengths))
        torus = _Torus(shape, lengths)
        function = coefficient

        @_equation("EQ-PDE-PERIOD-002")
        def reciprocal(x: Sequence[Any]) -> Any:
            """Return one divided by the coefficient.

            References:
                [EQ-PDE-PERIOD-002]. A quotient.

            """
            return 1.0 / function(x)

        ahead, back = _pieces(function, torus), _pieces(reciprocal, torus)
    else:
        picture, size = _pixels(coefficient)
        lengths = _lengths(period, len(size))
        times = _counts(1 if cells is None else cells, len(size))
        shape = tuple(n * t for n, t in zip(size, times, strict=True))
        torus = _Torus(shape, lengths)
        values = [
            picture[tuple(k // t for k, t in zip(place, times, strict=True))]
            for place in itertools.product(*map(range, shape))
        ]
        flat = [[0.0] * torus.size for _ in shape]
        ahead = _Pieces(values, flat, [0.0] * torus.size)
        back = _Pieces(
            [1.0 / v for v in values], flat, [math.ulp(1.0 / v) for v in values]
        )
    if min(ahead.center) <= 0.0 or min(back.center) <= 0.0:
        raise ValueError("the coefficient must be positive")
    potentials, first = _potentials(torus, ahead.center, accuracy)
    upper = _energy_of_potentials(torus, ahead, potentials)
    fluxes, second = _fluxes(torus, ahead.center, accuracy)
    lower = _bound_of_fluxes(torus, back, fluxes)
    mean, inverse = ahead.mean(), back.mean()
    return EffectiveProperty(
        lower,
        upper,
        mean,
        (1.0 / inverse[1], 1.0 / inverse[0] if inverse[0] > 0.0 else math.inf),
        shape,
        first + second,
        tuple(tuple(p) for p in potentials),
    )


@_equation("EQ-PDE-PERIOD-003")
def _lengths(period: Sequence[float] | None, count: int) -> tuple[float, ...]:
    """Return checked lengths of the period.

    Raises:
        ValueError: If their number does not fit.

    References:
        [EQ-PDE-PERIOD-003]. No equation is evaluated.

    """
    lengths = (1.0,) * count if period is None else tuple(map(float, period))
    if len(lengths) != count or not 1 <= count <= 3:
        raise ValueError("a period needs one to three lengths, one per variable")
    for v in lengths:
        positive_real(v, "period")
    return lengths


@_equation("EQ-PDE-PERIOD-003")
def _counts(cells: int | Sequence[int], count: int) -> tuple[int, ...]:
    """Return checked numbers of cells.

    Raises:
        ValueError: If their number does not fit.

    References:
        [EQ-PDE-PERIOD-003]. No equation is evaluated.

    """
    numbers = (cells,) * count if isinstance(cells, int) else tuple(cells)
    if len(numbers) != count:
        raise ValueError("one number of cells per variable is needed")
    return tuple(integer_at_least(n, "cells") for n in numbers)


@_equation("EQ-PDE-PERIOD-003")
def _pixels(
    picture: Sequence[Any],
) -> tuple[dict[tuple[int, ...], float], tuple[int, ...]]:
    """Return the numbers of a picture by place, and its size.

    Raises:
        ValueError: If the picture is irregular or a number is not positive.

    References:
        [EQ-PDE-PERIOD-003]. No equation is evaluated.

    """
    level: list[tuple[tuple[int, ...], Any]] = [((), picture)]
    size: list[int] = []
    while level and hasattr(level[0][1], "__len__"):
        count = len(level[0][1])
        if count == 0 or any(
            not hasattr(part, "__len__") or len(part) != count for _, part in level
        ):
            raise ValueError("a picture must be regular and not empty")
        size.append(count)
        level = [((*p, k), v) for p, part in level for k, v in enumerate(part)]
    if not 1 <= len(size) <= 3:
        raise ValueError("a picture has one to three directions")
    found = {p: float(v) for p, v in level}
    if not all(0.0 < v < math.inf for v in found.values()):
        raise ValueError("the coefficient must be positive")
    return found, tuple(size)


@_equation("EQ-PDE-PERIOD-003")
def _potentials(
    torus: _Torus, values: Sequence[float], accuracy: float
) -> tuple[list[list[float]], int]:
    """Return potentials at the corners that are near to the best ones.

    References:
        [EQ-PDE-PERIOD-003]. The coefficient of an edge is the mean value over the
        cells around it.

    """
    d = len(torus.shape)
    weights = []
    for j in range(d):
        w = list(values)
        for i in range(d):
            if i != j:
                w = [0.5 * (a + b) for a, b in zip(w, torus.last[i](w), strict=True)]
        weights.append(w)
    return torus.solved(weights, range(d), accuracy)


@_equation("EQ-PDE-PERIOD-003")
def _fluxes(
    torus: _Torus, values: Sequence[float], accuracy: float
) -> tuple[list[list[list[float]]], int]:
    """Return fluxes through the sides of the cells without any loss.

    References:
        [EQ-PDE-PERIOD-003]. The coefficient of a side is the harmonic mean of both
        cells. What the solver leaves is removed with the solver for equal cells.

    """
    d = len(torus.shape)
    weights = [
        [2.0 * a * b / (a + b) for a, b in zip(values, ahead(values), strict=True)]
        for ahead in torus.next
    ]
    pressures, count = torus.solved(weights, range(d), accuracy)
    found = []
    for j, p in enumerate(pressures):
        flux = [
            [t * (s + float(i == j)) for t, s in zip(w, slope, strict=True)]
            for i, (w, slope) in enumerate(zip(weights, torus.slopes(p), strict=True))
        ]
        for _ in range(2):
            rest, _ = torus.smooth(torus.losses(flux), [0.0] * torus.size)
            flux = [
                [f - s for f, s in zip(one, slope, strict=True)]
                for one, slope in zip(flux, torus.slopes(rest), strict=True)
            ]
        found.append(flux)
    return found, count


@_equation("EQ-PDE-PERIOD-001")
@_equation("EQ-PDE-PERIOD-002")
def _energy_of_potentials(
    torus: _Torus, medium: _Pieces, potentials: Sequence[Sequence[float]]
) -> Matrix:
    """Return the matrix of the energies of all pairs of potentials.

    References:
        [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002]. The slope in one direction is a
        polynomial of degree one in each of the others; its powers are integrated
        exactly.

    """
    d = len(torus.shape)
    top = [c + r for c, r in zip(medium.center, medium.radius, strict=True)]
    parts: list[list[Terms]] = []
    for i, p in enumerate(potentials):
        rows = []
        for j, slope in enumerate(torus.slopes(p)):
            terms: Terms = [((), [s + float(i == j) for s in slope])]
            for k in range(d):
                if k == j:
                    continue
                ahead = torus.next[k]
                split: Terms = []
                for name, v in terms:
                    w = ahead(v)
                    split.append(
                        (name, [0.5 * (a + b) for a, b in zip(v, w, strict=True)])
                    )
                    split.append(
                        ((*name, k), [b - a for a, b in zip(v, w, strict=True)])
                    )
                terms = split
            rows.append(terms)
        parts.append(rows)
    matrix = [[0.0] * d for _ in range(d)]
    for a in range(d):
        for b in range(a + 1):
            pieces: list[float] = []
            for j in range(d):
                left, right = dict(parts[a][j]), dict(parts[b][j])
                for name, u in left.items():
                    v = right[name]
                    share = 12.0 ** -len(name)
                    pieces.append(
                        share
                        * math.fsum(
                            t * x * y for t, x, y in zip(top, u, v, strict=True)
                        )
                    )
                    for k in range(d):
                        if k == j or k in name:
                            continue
                        other = tuple(sorted((*name, k)))
                        g, h = medium.slopes[k], torus.h[k]
                        pieces.append(
                            h
                            * share
                            / 12.0
                            * math.fsum(
                                s * (x * q + r * y)
                                for s, x, y, r, q in zip(
                                    g, u, v, left[other], right[other], strict=True
                                )
                            )
                        )
            matrix[a][b] = matrix[b][a] = math.fsum(pieces) / torus.size
    return _widened(matrix, 1.0)


@_equation("EQ-PDE-PERIOD-001")
@_equation("EQ-PDE-PERIOD-002")
def _bound_of_fluxes(
    torus: _Torus, medium: _Pieces, fluxes: Sequence[Sequence[Sequence[float]]]
) -> Matrix:
    """Return the matrix ``J V^(-1) J'`` of mean fluxes and their energies.

    References:
        [EQ-PDE-PERIOD-001], [EQ-PDE-PERIOD-002]. A flux changes linearly in its own
        direction and is constant in the others.

    """
    d = len(torus.shape)
    top = [c + r for c, r in zip(medium.center, medium.radius, strict=True)]
    halves = [
        [
            (
                [0.5 * (a + b) for a, b in zip(f, back(f), strict=True)],
                [a - b for a, b in zip(f, back(f), strict=True)],
            )
            for f, back in zip(flux, torus.last, strict=True)
        ]
        for flux in fluxes
    ]
    mean = tuple(
        tuple(math.fsum(halves[j][i][0]) / torus.size for j in range(d))
        for i in range(d)
    )
    energy = [[0.0] * d for _ in range(d)]
    for a in range(d):
        for b in range(a + 1):
            pieces = []
            for j in range(d):
                (m, s), (n, t) = halves[a][j], halves[b][j]
                g, h = medium.slopes[j], torus.h[j]
                pieces.append(
                    math.fsum(
                        c * (x * y + p * q / 12.0) + h * v * (x * q + p * y) / 12.0
                        for c, v, x, p, y, q in zip(top, g, m, s, n, t, strict=True)
                    )
                )
            energy[a][b] = energy[b][a] = math.fsum(pieces) / torus.size
    inner = inverse_spd(_widened(energy, 1.0))
    matrix = matmul(matmul(mean, inner), transpose(mean))
    return _widened(
        [[0.5 * (matrix[i][j] + matrix[j][i]) for j in range(d)] for i in range(d)],
        -1.0,
    )


@_equation("EQ-PDE-PERIOD-001")
def _widened(matrix: Sequence[Sequence[float]], sign: float) -> Matrix:
    """Return a symmetric matrix that is moved up or down by the room for rounding.

    References:
        [EQ-PDE-PERIOD-001]. A multiple of the unit matrix is added.

    """
    room = sign * _ROOM * max(row[i] for i, row in enumerate(matrix))
    return tuple(
        tuple(v + (room if i == j else 0.0) for j, v in enumerate(row))
        for i, row in enumerate(matrix)
    )
