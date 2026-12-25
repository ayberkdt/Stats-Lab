"""Laws of directions: von Mises-Fisher and Bingham.

A direction is a point of a sphere. All densities here belong to the uniform probability
measure on the sphere: the uniform law has the density one, and the density of any other
law says how much likelier a direction is than under the uniform law. Divide by the area
of the sphere, ``4 pi`` for directions in space, to get a density per unit of area.

``VonMisesFisher`` has one preferred direction. ``Bingham`` gives the same density to a
direction and to its opposite. That is right for axes, and for quaternions, whose two
signs are the same rotation.

The normalizing constant of the Bingham law is an integral over the sphere. It is
computed as an integral along a parabola in the complex plane, where the error falls
geometrically with the number of points, for every concentration
([EQ-DIR-BINGHAM-001]). The moments are integrals of the same form, so no differences
are needed for them.

Main entry points:
    ``VonMisesFisher``: density, moments, samples, fit and fusion.
    ``Bingham``: the same for axes.

Assumptions:
    The dimension is that of the space in which the unit vectors live: 3 for directions
    in space, 4 for quaternions.

Common pitfalls:
    - The parameter matrix of a Bingham law is determined up to a multiple of the unit
      matrix. Compare moments, not matrices.
    - The concentration that fits a few directions best is too large on average.

References:
    [EQ-DIR-VMF-001], [EQ-DIR-BINGHAM-001], [EQ-DIR-BINGHAM-002],
    [EQ-DIR-BINGHAM-003], [REF-MARDIA-JUPP-1999].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    matmul,
    solve_spd,
    symmetric_eigen,
    symmetrize,
    transpose,
)
from uncertis.stats.directional._bessel import gap, log_mean_exponential, ratio

__all__ = ["Bingham", "VonMisesFisher"]

_UNIT = 1e-9


@dataclass(frozen=True)
class VonMisesFisher:
    """The law with the density ``exp(k m . x) / c`` on the unit sphere.

    Reference measure: the uniform probability measure on the sphere.

    Args:
        mean: The preferred direction, a unit vector.
        concentration: The number ``k``; zero is the uniform law.

    Raises:
        ValueError: If the vector has no length one or the number is negative.

    References:
        [EQ-DIR-VMF-001], [REF-MARDIA-JUPP-1999].

    """

    mean: Vector
    concentration: float

    @_equation("EQ-DIR-VMF-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        mean = _unit(self.mean, "mean")
        if len(mean) < 2:
            raise ValueError("a direction needs at least two coordinates")
        if not 0.0 <= self.concentration < math.inf:
            raise ValueError("concentration must be finite and not negative")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "concentration", float(self.concentration))

    @property
    @_equation("EQ-DIR-VMF-001")
    def dimension(self) -> int:
        """Return the number of coordinates.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        return len(self.mean)

    @property
    @_equation("EQ-DIR-VMF-001")
    def log_constant(self) -> float:
        """Return ``log c``, the logarithm of the mean of ``exp(k m . x)``.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        return log_mean_exponential(0.5 * self.dimension - 1.0, self.concentration)

    @property
    @_equation("EQ-DIR-VMF-001")
    def mean_length(self) -> float:
        """Return the length of the mean vector ``E x``.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        return ratio(0.5 * self.dimension - 1.0, self.concentration)

    @_equation("EQ-DIR-VMF-001")
    def log_density(self, direction: Sequence[float]) -> float:
        """Return the logarithm of the density at a unit vector.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        x = _unit(direction, "direction")
        if len(x) != self.dimension:
            raise ValueError("the direction has another dimension")
        # 1 - m . x from the difference keeps its digits near the mean.
        chord = math.fsum((a - b) ** 2 for a, b in zip(self.mean, x, strict=True))
        return self.concentration - self.log_constant - 0.5 * self.concentration * chord

    @_equation("EQ-DIR-VMF-001")
    def second_moment(self) -> Matrix:
        """Return the matrix ``E x x'``.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        d, k = self.dimension, self.concentration
        across = self.mean_length / k if k > 1e-150 else 1.0 / d
        return tuple(
            tuple(
                (across if i == j else 0.0) + (1.0 - d * across) * a * b
                for j, b in enumerate(self.mean)
            )
            for i, a in enumerate(self.mean)
        )

    @_equation("EQ-DIR-VMF-001")
    def divergence(self, other: VonMisesFisher) -> float:
        """Return the divergence of Kullback and Leibler from another law to this one.

        It is the mean of ``log(p / q)`` under this law ``p``.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        if other.dimension != self.dimension:
            raise ValueError("the laws have different dimensions")
        order = 0.5 * self.dimension - 1.0
        k, other_k = self.concentration, other.concentration
        chord = math.fsum(
            (a - b) ** 2 for a, b in zip(self.mean, other.mean, strict=True)
        )
        length = self.mean_length
        # (k - other_k) - (log c - log other_c) - ... with the large parts cancelled.
        first = (k - self.log_constant) - (other_k - other.log_constant)
        loss = gap(order, k)
        value = first - k * loss + other_k * (loss + 0.5 * length * chord)
        return max(0.0, value)

    @_equation("EQ-DIR-VMF-001")
    def fused(self, other: VonMisesFisher) -> tuple[VonMisesFisher, float]:
        """Return the normalized product of two densities and the logarithm of its mean.

        For a prior law and the likelihood of a measured direction these are the
        posterior law and the logarithm of the evidence.

        References:
            [EQ-DIR-VMF-001]. No other equation is evaluated.

        """
        if other.dimension != self.dimension:
            raise ValueError("the laws have different dimensions")
        total = [
            self.concentration * a + other.concentration * b
            for a, b in zip(self.mean, other.mean, strict=True)
        ]
        size = math.hypot(*total)
        mean = tuple(v / size for v in total) if size > 0.0 else self.mean
        law = VonMisesFisher(mean, size)
        evidence = law.log_constant - self.log_constant - other.log_constant
        return law, evidence

    @_equation("EQ-DIR-VMF-001")
    @_source("REF-WOOD-1994", where=None, relation="background")
    def sample(self, count: int, seed: int | RandomStream) -> tuple[Vector, ...]:
        """Return independent directions.

        References:
            [EQ-DIR-VMF-001], [REF-WOOD-1994].

        """
        if count < 1:
            raise ValueError("count must be positive")
        generator = resolve_stream(seed).generator()
        d, k = self.dimension, self.concentration
        m = d - 1.0
        # b = (-2 k + (4 k^2 + m^2)^(1/2)) / m without cancellation.
        b = m / (2.0 * k + math.sqrt(4.0 * k * k + m * m))
        x0 = (1.0 - b) / (1.0 + b)
        top = k * x0 + m * math.log1p(-x0 * x0)
        found = []
        for _ in range(count):
            while True:
                z = generator.betavariate(0.5 * m, 0.5 * m)
                bottom = 1.0 - (1.0 - b) * z
                w = (1.0 - (1.0 + b) * z) / bottom
                u = 1.0 - generator.random()
                if k * w + m * math.log(1.0 - x0 * w) - top >= math.log(u):
                    break
            # 1 - w = 2 b z / bottom keeps its digits near the mean.
            rest = 2.0 * b * z / bottom
            found.append(_around(self.mean, 1.0 - rest, rest, generator))
        return tuple(found)

    @classmethod
    @_equation("EQ-DIR-VMF-002")
    @_source("REF-MARDIA-JUPP-1999", where=None, relation="background")
    def fit(
        cls,
        directions: Sequence[Sequence[float]],
        weights: Sequence[float] | None = None,
    ) -> VonMisesFisher:
        """Return the law with the largest likelihood.

        Raises:
            ValueError: If all directions are equal, so that no largest value exists, or
                if they cancel, so that no mean direction exists.

        References:
            [EQ-DIR-VMF-002], [REF-MARDIA-JUPP-1999].

        """
        data = [_unit(x, "direction") for x in directions]
        shares = _shares(weights, len(data))
        d = len(data[0])
        if any(len(x) != d for x in data):
            raise ValueError("the directions have different dimensions")
        total = [
            math.fsum(w * x[i] for w, x in zip(shares, data, strict=True))
            for i in range(d)
        ]
        length = math.hypot(*total)
        if length < 1e-14:
            raise ValueError("the directions cancel; no direction is preferred")
        mean = tuple(v / length for v in total)
        # 1 - length = sum w |x - m|^2 / 2 without cancellation.
        rest = 0.5 * math.fsum(
            w * math.fsum((a - b) ** 2 for a, b in zip(x, mean, strict=True))
            for w, x in zip(shares, data, strict=True)
        )
        if rest <= 1e-30:
            raise ValueError(
                "all directions are equal; the concentration is not bounded"
            )
        order = 0.5 * d - 1.0
        k = (1.0 - rest) * (d - (1.0 - rest) ** 2) / (rest * (2.0 - rest))
        for _ in range(100):
            loss = gap(order, k)
            # The derivative of the gap is (d - 1) A / k - (1 - A^2).
            slope = loss * (2.0 - loss) - (d - 1.0) * (1.0 - loss) / k
            step = (loss - rest) / slope
            following = k + step if k + step > 0.0 else 0.5 * k
            done = abs(following - k) <= 1e-13 * k
            k = following
            if done:
                break
        return cls(mean, k)


@dataclass(frozen=True)
class Bingham:
    """The law with the density ``exp(x' A x) / c`` on the unit sphere.

    Reference measure: the uniform probability measure on the sphere.

    Args:
        matrix: The symmetric matrix ``A``.

    Raises:
        ValueError: If the matrix is not symmetric.

    References:
        [EQ-DIR-BINGHAM-001], [REF-MARDIA-JUPP-1999].

    """

    matrix: Matrix
    _values: Vector = field(init=False, repr=False)
    _axes: Matrix = field(init=False, repr=False)

    @_equation("EQ-DIR-BINGHAM-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        a = symmetrize(as_matrix(self.matrix, name="matrix", square=True))
        size = max(max(map(abs, row)) for row in a)
        for row, other in zip(a, self.matrix, strict=True):
            if any(abs(x - y) > 1e-9 * size for x, y in zip(row, other, strict=True)):
                raise ValueError("the matrix must be symmetric")
        if len(a) < 2:
            raise ValueError("a direction needs at least two coordinates")
        values, vectors = symmetric_eigen(a)
        columns = transpose(vectors)
        order = sorted(range(len(a)), key=lambda i: -values[i])
        object.__setattr__(self, "matrix", a)
        object.__setattr__(self, "_values", tuple(values[i] for i in order))
        object.__setattr__(self, "_axes", tuple(columns[i] for i in order))

    @property
    @_equation("EQ-DIR-BINGHAM-001")
    def dimension(self) -> int:
        """Return the number of coordinates.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        return len(self.matrix)

    @property
    @_equation("EQ-DIR-BINGHAM-001")
    def mode(self) -> Vector:
        """Return one of the two opposite directions with the largest density.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        return self._axes[0]

    @cached_property
    @_equation("EQ-DIR-BINGHAM-001")
    def _integrals(self) -> tuple[float, Vector]:
        """Return the constant and the mean squares for the shifted eigenvalues.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        top = self._values[0]
        gaps = tuple(top - v for v in self._values)
        return _sphere_integrals(gaps)

    @property
    @_equation("EQ-DIR-BINGHAM-001")
    def log_constant(self) -> float:
        """Return ``log c``, the logarithm of the mean of ``exp(x' A x)``.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        return self._values[0] + math.log(self._integrals[0])

    @_equation("EQ-DIR-BINGHAM-001")
    def log_density(self, direction: Sequence[float]) -> float:
        """Return the logarithm of the density at a unit vector.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        x = _unit(direction, "direction")
        if len(x) != self.dimension:
            raise ValueError("the direction has another dimension")
        top = self._values[0]
        total = math.fsum(
            (v - top) * math.fsum(a * b for a, b in zip(axis, x, strict=True)) ** 2
            for v, axis in zip(self._values, self._axes, strict=True)
        )
        return total - math.log(self._integrals[0])

    @_equation("EQ-DIR-BINGHAM-001")
    def second_moment(self) -> Matrix:
        """Return the matrix ``E x x'``.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        return _in_axes(self._integrals[1], self._axes)

    @_equation("EQ-DIR-BINGHAM-001")
    def divergence(self, other: Bingham) -> float:
        """Return the divergence of Kullback and Leibler from another law to this one.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        if other.dimension != self.dimension:
            raise ValueError("the laws have different dimensions")
        moment = self.second_moment()
        own = math.fsum(
            (v - self._values[0]) * m
            for v, m in zip(self._values, self._integrals[1], strict=True)
        )
        rest = 0.0
        for v, axis in zip(other._values, other._axes, strict=True):
            square = math.fsum(
                a * math.fsum(p * b for p, b in zip(row, axis, strict=True))
                for a, row in zip(axis, moment, strict=True)
            )
            rest += (v - other._values[0]) * square
        value = (own - math.log(self._integrals[0])) - (
            rest - math.log(other._integrals[0])
        )
        return max(0.0, value)

    @_equation("EQ-DIR-BINGHAM-001")
    def fused(self, other: Bingham) -> tuple[Bingham, float]:
        """Return the normalized product of two densities and the logarithm of its mean.

        References:
            [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

        """
        if other.dimension != self.dimension:
            raise ValueError("the laws have different dimensions")
        law = Bingham(
            tuple(
                tuple(a + b for a, b in zip(r, s, strict=True))
                for r, s in zip(self.matrix, other.matrix, strict=True)
            )
        )
        return law, law.log_constant - self.log_constant - other.log_constant

    @_equation("EQ-DIR-BINGHAM-003")
    @_source("REF-KENT-GANEIBER-MARDIA-2018", where=None, relation="background")
    def sample(self, count: int, seed: int | RandomStream) -> tuple[Vector, ...]:
        """Return independent directions.

        References:
            [EQ-DIR-BINGHAM-003], [REF-KENT-GANEIBER-MARDIA-2018].

        """
        if count < 1:
            raise ValueError("count must be positive")
        generator = resolve_stream(seed).generator()
        d = self.dimension
        gaps = [self._values[0] - v for v in self._values]
        b = _envelope(gaps)
        spread = [1.0 + 2.0 * g / b for g in gaps]
        top = -0.5 * (d - b) + 0.5 * d * math.log(d / b)
        found = []
        for _ in range(count):
            while True:
                y = [generator.gauss(0.0, 1.0) / math.sqrt(s) for s in spread]
                size = math.hypot(*y)
                x = [v / size for v in y]
                flat = math.fsum(g * v * v for g, v in zip(gaps, x, strict=True))
                wide = math.fsum(s * v * v for s, v in zip(spread, x, strict=True))
                u = 1.0 - generator.random()
                if -flat + 0.5 * d * math.log(wide) - top >= math.log(u):
                    break
            found.append(
                tuple(
                    math.fsum(
                        v * axis[i] for v, axis in zip(x, self._axes, strict=True)
                    )
                    for i in range(d)
                )
            )
        return tuple(found)

    @classmethod
    @_equation("EQ-DIR-BINGHAM-002")
    @_source("REF-MARDIA-JUPP-1999", where=None, relation="background")
    @_source("REF-CHEN-TANAKA-2021", where=None, relation="background")
    def from_second_moment(cls, moment: Sequence[Sequence[float]]) -> Bingham:
        """Return the law with a given matrix ``E x x'``.

        This is also the law with the largest likelihood for data with this matrix of
        mean products.

        Raises:
            ValueError: If the matrix is not symmetric with the trace one, or if it is
                singular: then the largest likelihood is not reached.
            ArithmeticError: If the search fails.

        References:
            [EQ-DIR-BINGHAM-002], [REF-MARDIA-JUPP-1999], [REF-CHEN-TANAKA-2021].

        """
        s = symmetrize(as_matrix(moment, name="moment", square=True))
        if abs(math.fsum(s[i][i] for i in range(len(s))) - 1.0) > 1e-9:
            raise ValueError("the matrix must have the trace one")
        values, vectors = symmetric_eigen(s)
        columns = transpose(vectors)
        order = sorted(range(len(s)), key=lambda i: -values[i])
        shares = [values[i] for i in order]
        if shares[-1] <= 1e-15:
            raise ValueError("the matrix is singular; the law is not bounded")
        gaps = _matched(shares)
        return cls(_in_axes(tuple(-g for g in gaps), tuple(columns[i] for i in order)))

    @classmethod
    @_equation("EQ-DIR-BINGHAM-002")
    @_source("REF-MARDIA-JUPP-1999", where=None, relation="background")
    def fit(
        cls,
        directions: Sequence[Sequence[float]],
        weights: Sequence[float] | None = None,
    ) -> Bingham:
        """Return the law with the largest likelihood.

        References:
            [EQ-DIR-BINGHAM-002], [REF-MARDIA-JUPP-1999].

        """
        data = [_unit(x, "direction") for x in directions]
        shares = _shares(weights, len(data))
        d = len(data[0])
        if any(len(x) != d for x in data):
            raise ValueError("the directions have different dimensions")
        moment = [
            [
                math.fsum(w * x[i] * x[j] for w, x in zip(shares, data, strict=True))
                for j in range(d)
            ]
            for i in range(d)
        ]
        trace = math.fsum(moment[i][i] for i in range(d))
        return cls.from_second_moment([[v / trace for v in row] for row in moment])


# --------------------------------------------------------------------------
# Integrals over the sphere along a parabola in the complex plane.


@_equation("EQ-DIR-BINGHAM-001")
@_source("REF-KUME-WOOD-2005", where=None, relation="background")
def _sphere_integrals(gaps: Sequence[float]) -> tuple[float, Vector]:
    """Return the mean of ``exp(-sum g_i x_i^2)`` and the mean squares of the ``x_i``.

    References:
        [EQ-DIR-BINGHAM-001], [REF-KUME-WOOD-2005]. No other equation is evaluated.

    """
    size, first, _ = _parabola(gaps, second=False)
    return size, tuple(v / size for v in first)


@_equation("EQ-DIR-BINGHAM-001")
@_source("REF-KUME-WOOD-2005", where=None, relation="background")
@_source("REF-WEIDEMAN-TREFETHEN-2007", where=None, relation="background")
def _parabola(
    gaps: Sequence[float], *, second: bool
) -> tuple[float, list[float], list[list[float]]]:
    """Return the constant and its first and second derivatives, up to signs.

    ``Gamma(d/2) / (2 pi i) integral e^z prod_i (z + g_i)^(-1/2) dz`` along
    ``z = m (i u + 1)^2``.

    References:
        [EQ-DIR-BINGHAM-001], [REF-KUME-WOOD-2005], [REF-WEIDEMAN-TREFETHEN-2007]. No
        other equation is evaluated.

    """
    d = len(gaps)
    count = 12 + 2 * d + d // 2
    width = 3.0 / count
    scale = math.pi * count / 12.0
    lead = math.lgamma(0.5 * d)
    total = 0.0
    first = [0.0] * d
    square = [[0.0] * d for _ in range(d)]
    for k in range(count):
        side = complex(1.0, (k + 0.5) * width)
        z = scale * side * side
        # The factors of dz / (2 pi i); the lower half of the curve is the conjugate.
        weight = cmath.exp(z + lead) * side * (2.0 * scale * width / math.pi)
        inverse = [1.0 / (z + g) for g in gaps]
        for v in inverse:
            weight *= cmath.sqrt(v)
        total += weight.real
        halves = [0.5 * weight * v for v in inverse]
        for i, v in enumerate(halves):
            first[i] += v.real
            if second:
                for j in range(i, d):
                    factor = 1.5 if i == j else 0.5
                    square[i][j] += (factor * v * inverse[j]).real
    if second:
        for i in range(d):
            for j in range(i):
                square[i][j] = square[j][i]
    return total, first, square


@_equation("EQ-DIR-BINGHAM-002")
def _matched(shares: Sequence[float]) -> list[float]:
    """Return ``g_i >= 0`` with the smallest zero so that ``E x_i^2`` are the shares.

    ``-sum g_i s_i - log c(g)`` is concave; Newton's method with shorter steps finds its
    maximum.

    References:
        [EQ-DIR-BINGHAM-002]. No other equation is evaluated.

    """
    d = len(shares)
    free = list(range(1, d))
    gaps = [0.0, *(max(0.0, 0.5 / shares[i] - 0.5 / shares[0]) for i in free)]

    @_equation("EQ-DIR-BINGHAM-002")
    def height(g: Sequence[float]) -> tuple[float, list[float], list[list[float]]]:
        """Return the function with the mean squares and mean products of squares.

        References:
            [EQ-DIR-BINGHAM-002]. No other equation is evaluated.

        """
        size, first, square = _parabola(g, second=True)
        value = -math.fsum(a * b for a, b in zip(g, shares, strict=True))
        means = [v / size for v in first]
        return value - math.log(size), means, [[v / size for v in r] for r in square]

    value, means, products = height(gaps)
    for _ in range(200):
        slope = [means[i] - shares[i] for i in free]
        if all(abs(e) <= 1e-13 * shares[i] for e, i in zip(slope, free, strict=True)):
            break
        curvature = tuple(
            tuple(products[i][j] - means[i] * means[j] for j in free) for i in free
        )
        # Scaling by the shares keeps the matrix well conditioned.
        scaled = tuple(
            tuple(c / (shares[i] * shares[j]) for c, j in zip(row, free, strict=True))
            for row, i in zip(curvature, free, strict=True)
        )
        move = solve_spd(
            scaled, tuple(e / shares[i] for e, i in zip(slope, free, strict=True))
        )
        gain = math.fsum(
            m * e / shares[i] for m, e, i in zip(move, slope, free, strict=True)
        )
        if gain <= 1e-26:
            break
        share = 1.0
        while True:
            trial = [0.0] * d
            for m, i in zip(move, free, strict=True):
                trial[i] = gaps[i] + share * m / shares[i]
            if min(trial) >= -0.5:
                found = height(trial)
                if found[0] >= value + 0.25 * share * gain or share * gain < 1e-13:
                    break
            share *= 0.5
            if share < 1e-10:
                raise ArithmeticError("the parameters of the law were not found")
        gaps, (value, means, products) = trial, found
    low = min(gaps)
    return [g - low for g in gaps]


@_equation("EQ-DIR-BINGHAM-003")
def _envelope(gaps: Sequence[float]) -> float:
    """Return ``b`` with ``sum_i 1 / (b + 2 g_i) = 1``, the best envelope for samples.

    References:
        [EQ-DIR-BINGHAM-003]. No other equation is evaluated.

    """
    low, high = 0.0, float(len(gaps))
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        if math.fsum(1.0 / (middle + 2.0 * g) for g in gaps) > 1.0:
            low = middle
        else:
            high = middle
    return high


# --------------------------------------------------------------------------
# Small helpers.


@_source("REF-MARDIA-JUPP-1999", where=None, relation="background")
def _unit(vector: Sequence[float], name: str) -> Vector:
    """Return a vector of length one, scaled if it is close to that.

    References:
        [REF-MARDIA-JUPP-1999]. No numbered equation is evaluated.

    """
    x = as_vector(vector, name=name)
    size = math.hypot(*x)
    if not abs(size - 1.0) < _UNIT:
        raise ValueError(f"{name} must have the length one")
    return tuple(v / size for v in x)


@_source("REF-MARDIA-JUPP-1999", where=None, relation="background")
def _shares(weights: Sequence[float] | None, count: int) -> list[float]:
    """Return weights with the sum one.

    References:
        [REF-MARDIA-JUPP-1999]. No numbered equation is evaluated.

    """
    if count == 0:
        raise ValueError("at least one direction is needed")
    if weights is None:
        return [1.0 / count] * count
    shares = [float(w) for w in weights]
    total = math.fsum(shares)
    if len(shares) != count or any(not w >= 0.0 for w in shares):
        raise ValueError("one weight that is not negative is needed for each direction")
    if not 0.0 < total < math.inf:
        raise ValueError("the weights must have a positive sum")
    return [w / total for w in shares]


@_equation("EQ-DIR-BINGHAM-001")
def _in_axes(values: Vector, axes: Matrix) -> Matrix:
    """Return ``sum_i v_i a_i a_i'``.

    References:
        [EQ-DIR-BINGHAM-001]. No other equation is evaluated.

    """
    scaled = tuple(
        tuple(v * a for a in axis) for v, axis in zip(values, axes, strict=True)
    )
    return symmetrize(matmul(transpose(axes), scaled))


@_equation("EQ-DIR-VMF-001")
def _around(mean: Vector, along: float, rest: float, generator: object) -> Vector:
    """Return a unit vector with a given part along the mean and a random direction.

    References:
        [EQ-DIR-VMF-001]. No other equation is evaluated.

    """
    gauss = generator.gauss  # type: ignore[attr-defined]
    while True:
        y = [gauss(0.0, 1.0) for _ in mean]
        inner = math.fsum(a * b for a, b in zip(y, mean, strict=True))
        side = [a - inner * b for a, b in zip(y, mean, strict=True)]
        size = math.hypot(*side)
        if size > 1e-8:
            break
    across = math.sqrt(rest * (2.0 - rest)) / size
    found = [along * m + across * s for m, s in zip(mean, side, strict=True)]
    length = math.hypot(*found)
    return tuple(v / length for v in found)
