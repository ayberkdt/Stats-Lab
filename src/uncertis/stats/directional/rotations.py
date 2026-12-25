"""Laws of rotations: matrix Fisher and the law after a rotational diffusion.

All densities belong to the Haar probability measure, the only one that does not change
when all rotations are turned: a uniform random attitude has the density one.

``MatrixFisher`` has the density ``exp(trace(F' R)) / c(F)``. Measured directions change
only the matrix ``F``: every star with a known direction adds one product to it. So the
exact posterior law of an attitude that does not move is available without a filter
([EQ-DIR-FISHER-002]). In quaternions the law is a Bingham law, which gives its
constant, its moments and its samples.

``DiffusedRotation`` is the law of an attitude after its rate was white noise without a
preferred axis. For a small variance it looks like a normal law of the rotation vector.

Main entry points:
    ``MatrixFisher``: density, moments, samples, fit and measured directions.
    ``DiffusedRotation``: density, moments and samples.

Assumptions:
    Rotations are elements of :data:`~uncertis.numerics.lie.SO3`.

Common pitfalls:
    - One measured direction leaves the rotation about it free. The law then has no
      small covariance, whatever the concentration is.

References:
    [EQ-DIR-FISHER-001], [EQ-DIR-FISHER-002], [EQ-LIE-HARM-003], [REF-LEE-2018B],
    [REF-NIKOLAYEV-SAVYOLOV-1997], [REF-MARDIA-JUPP-1999].

"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_int
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.lie import SO3, GroupElement
from uncertis.numerics.linalg import Matrix, as_matrix, inverse_spd, matmul, transpose
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.stats.directional._bessel import log_mean_exponential
from uncertis.stats.directional.sphere import Bingham

__all__ = ["DiffusedRotation", "MatrixFisher"]


@dataclass(frozen=True)
class MatrixFisher:
    """The law with the density ``exp(trace(F' R)) / c(F)`` on the rotations.

    Reference measure: the Haar probability measure.

    Args:
        matrix: The matrix ``F`` with three rows and columns; zero is the uniform law.

    References:
        [EQ-DIR-FISHER-001], [REF-LEE-2018B], [REF-MARDIA-JUPP-1999].

    """

    matrix: Matrix

    @_equation("EQ-DIR-FISHER-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        f = as_matrix(self.matrix, name="matrix", square=True)
        if len(f) != 3:
            raise ValueError("the matrix must have three rows")
        object.__setattr__(self, "matrix", f)

    @cached_property
    @_equation("EQ-DIR-FISHER-001")
    def quaternion_law(self) -> Bingham:
        """Return the law of the quaternion, which does not see its sign.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        return Bingham(_davenport(self.matrix))

    @classmethod
    @_equation("EQ-DIR-FISHER-001")
    def uniform(cls) -> MatrixFisher:
        """Return the law of an attitude about which nothing is known.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        return cls(((0.0,) * 3,) * 3)

    @property
    @_equation("EQ-DIR-FISHER-001")
    def log_constant(self) -> float:
        """Return ``log c(F)``.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        return self.quaternion_law.log_constant

    @property
    @_equation("EQ-DIR-FISHER-001")
    def mode(self) -> GroupElement:
        """Return the rotation with the largest density.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        return SO3.element(self.quaternion_law.mode)

    @_equation("EQ-DIR-FISHER-001")
    def log_density(self, rotation: GroupElement) -> float:
        """Return the logarithm of the density.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        return self.quaternion_law.log_density(rotation.data)

    @_equation("EQ-DIR-FISHER-001")
    def mean_matrix(self) -> Matrix:
        """Return ``E R``, a matrix that is no rotation.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        return _rotation_of_moment(self.quaternion_law.second_moment())

    @_equation("EQ-DIR-FISHER-002")
    @_source("REF-LEE-2018B", where=None, relation="background")
    def with_direction(
        self,
        body: Sequence[float],
        reference: Sequence[float],
        concentration: float,
    ) -> tuple[MatrixFisher, float]:
        """Return the law after a direction was measured, and the log-evidence.

        The measured direction ``b`` in the body has the law of von Mises and Fisher
        with the mean ``R' r``: the direction ``r`` in the base frame as seen from the
        body.

        Args:
            body: The measured unit vector in the body.
            reference: The unit vector in the base frame.
            concentration: ``1 / s^2`` for a small error of ``s`` radian in each
                direction.

        References:
            [EQ-DIR-FISHER-002], [REF-LEE-2018B].

        """
        if not 0.0 <= concentration < math.inf:
            raise ValueError("concentration must be finite and not negative")
        b, r = (_direction(v) for v in (body, reference))
        law = MatrixFisher(
            tuple(
                tuple(f + concentration * p * q for f, q in zip(row, b, strict=True))
                for row, p in zip(self.matrix, r, strict=True)
            )
        )
        lost = log_mean_exponential(0.5, concentration)
        return law, law.log_constant - self.log_constant - lost

    @_equation("EQ-DIR-FISHER-001")
    def fused(self, other: MatrixFisher) -> tuple[MatrixFisher, float]:
        """Return the normalized product of two densities and the logarithm of its mean.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        law = MatrixFisher(
            tuple(
                tuple(a + b for a, b in zip(r, s, strict=True))
                for r, s in zip(self.matrix, other.matrix, strict=True)
            )
        )
        return law, law.log_constant - self.log_constant - other.log_constant

    @_equation("EQ-DIR-FISHER-001")
    @_source("REF-LEE-2018B", where=None, relation="background")
    def small_angle_covariance(self) -> Matrix:
        """Return the covariance of ``log(mode' R)`` that belongs to small angles.

        This is an estimate. Its relative error is of the size of the variances.

        Raises:
            ValueError: If the density does not fall in every direction.

        References:
            [EQ-DIR-FISHER-001], [REF-LEE-2018B].

        """
        s = matmul(transpose(self.mode.matrix()), self.matrix)
        trace = s[0][0] + s[1][1] + s[2][2]
        precision = tuple(
            tuple(
                (trace if i == j else 0.0) - 0.5 * (s[i][j] + s[j][i]) for j in range(3)
            )
            for i in range(3)
        )
        try:
            return inverse_spd(precision)
        except ValueError:
            raise ValueError("the law leaves a rotation free") from None

    @_equation("EQ-DIR-FISHER-001")
    def sample(self, count: int, seed: int | RandomStream) -> tuple[GroupElement, ...]:
        """Return independent rotations.

        References:
            [EQ-DIR-FISHER-001]. No other equation is evaluated.

        """
        return tuple(SO3.element(q) for q in self.quaternion_law.sample(count, seed))

    @classmethod
    @_equation("EQ-DIR-FISHER-001")
    @_source("REF-MARDIA-JUPP-1999", where=None, relation="background")
    def from_mean_matrix(cls, mean: Sequence[Sequence[float]]) -> MatrixFisher:
        """Return the law with a given matrix ``E R``.

        This is also the law with the largest likelihood for rotations with this
        average.

        Raises:
            ValueError: If no law has this average.

        References:
            [EQ-DIR-FISHER-001], [REF-MARDIA-JUPP-1999].

        """
        m = as_matrix(mean, name="mean", square=True)
        if len(m) != 3:
            raise ValueError("the matrix must have three rows")
        # E q q' = (I + K(M)) / 4 with the matrix K of the law.
        k = _davenport(m)
        moment = tuple(
            tuple(0.25 * ((i == j) + v) for j, v in enumerate(row))
            for i, row in enumerate(k)
        )
        return cls(_from_davenport(Bingham.from_second_moment(moment).matrix))

    @classmethod
    @_equation("EQ-DIR-FISHER-001")
    @_source("REF-MARDIA-JUPP-1999", where=None, relation="background")
    def fit(
        cls, rotations: Sequence[GroupElement], weights: Sequence[float] | None = None
    ) -> MatrixFisher:
        """Return the law with the largest likelihood.

        Raises:
            ValueError: If there are fewer than four rotations in general position.

        References:
            [EQ-DIR-FISHER-001], [REF-MARDIA-JUPP-1999].

        """
        law = Bingham.fit([r.data for r in rotations], weights)
        return cls(_from_davenport(law.matrix))


@dataclass(frozen=True)
class DiffusedRotation:
    """The law of ``m g`` when ``g`` has diffused without a preferred axis.

    Reference measure: the Haar probability measure.

    Args:
        mean: The rotation at the start.
        variance: Rate of the noise about each axis times the duration. For small values
            it is the variance of the rotation about each axis.

    References:
        [EQ-LIE-HARM-003], [EQ-DIR-DIFFUSED-001], [REF-NIKOLAYEV-SAVYOLOV-1997].

    """

    mean: GroupElement
    variance: float

    @_equation("EQ-DIR-DIFFUSED-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        if self.mean.group != SO3:
            raise ValueError("the mean must be a rotation of the space")
        if not 0.0 < self.variance < math.inf:
            raise ValueError("variance must be positive and finite")

    @property
    @_equation("EQ-DIR-DIFFUSED-001")
    def mean_factor(self) -> float:
        """Return the number ``f`` with ``E R = f m``.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        return math.exp(-self.variance)

    @_equation("EQ-DIR-DIFFUSED-001")
    def density(self, rotation: GroupElement) -> float:
        """Return the density, which depends on the angle from the mean only.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        return _angle_density(SO3.angle(self.mean, rotation), self.variance)

    @_equation("EQ-DIR-DIFFUSED-001")
    def composed(self, other: DiffusedRotation) -> DiffusedRotation:
        """Return the law of the product of two independent rotations; it is exact.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        return DiffusedRotation(self.mean @ other.mean, self.variance + other.variance)

    @cached_property
    @_equation("EQ-DIR-DIFFUSED-001")
    def _table(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return angles with the probability of a smaller angle.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        top = min(math.pi, 12.0 * math.sqrt(self.variance))
        panels = 60
        nodes, weights = uniform_gauss_rule(12)
        places, sums = [0.0], [0.0]
        width = top / panels
        for k in range(panels):
            part = math.fsum(
                w * _weight(width * (k + 0.5 * (1.0 + x)), self.variance)
                for x, w in zip(nodes, weights, strict=True)
            )
            places.append(width * (k + 1))
            sums.append(sums[-1] + width * part)
        return tuple(places), tuple(sums)

    @_equation("EQ-DIR-DIFFUSED-001")
    def angle_probability(self, angle: float) -> float:
        """Return the probability that the angle from the mean is not larger.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        if math.isnan(angle):
            raise ValueError("angle must be a number")
        places, sums = self._table
        if angle <= 0.0:
            return 0.0
        if angle >= places[-1]:
            return 1.0
        k = bisect.bisect_right(places, angle) - 1
        nodes, weights = uniform_gauss_rule(12)
        width = angle - places[k]
        part = math.fsum(
            w * _weight(places[k] + 0.5 * width * (1.0 + x), self.variance)
            for x, w in zip(nodes, weights, strict=True)
        )
        return min(1.0, (sums[k] + width * part) / sums[-1])

    @_equation("EQ-DIR-DIFFUSED-001")
    def angle_quantile(self, probability: float) -> float:
        """Return the angle that is not exceeded with a given probability.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        if not 0.0 <= probability < 1.0:
            raise ValueError("probability must be in [0, 1)")
        places, sums = self._table
        k = min(bisect.bisect_right(sums, probability * sums[-1]) - 1, len(places) - 2)
        low, high = places[k], places[k + 1]
        for _ in range(60):
            middle = 0.5 * (low + high)
            if middle in (low, high):
                break
            if self.angle_probability(middle) < probability:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    @_equation("EQ-DIR-DIFFUSED-001")
    def sample(self, count: int, seed: int | RandomStream) -> tuple[GroupElement, ...]:
        """Return independent rotations.

        References:
            [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

        """
        positive_int(count, "count")
        generator = resolve_stream(seed).generator()
        deviation = math.sqrt(self.variance)
        small = self.variance <= 1.0
        largest = 1.28 if small else _angle_density(0.0, self.variance)
        found: list[GroupElement] = []
        while len(found) < count:
            if small:
                # A normal rotation vector, kept with the quotient of both densities.
                step = [generator.gauss(0.0, deviation) for _ in range(3)]
                angle = math.hypot(*step)
                if angle >= math.pi:
                    continue
                plain = math.exp(-0.5 * angle * angle / self.variance)
                lead = 0.5 * _angle_sum(angle, self.variance)
                wave = 2.0 * math.sin(0.5 * angle) / angle if angle else 1.0
                quotient = lead * wave * wave / plain
                move = SO3.exp(step)
            else:
                q = [generator.gauss(0.0, 1.0) for _ in range(4)]
                size = math.hypot(*q)
                move = GroupElement(SO3, tuple(v / size for v in q))
                angle = SO3.angle(SO3.identity(), move)
                quotient = _angle_density(angle, self.variance)
            if quotient >= largest * generator.random():
                found.append(self.mean @ move)
        return tuple(found)


@_equation("EQ-DIR-DIFFUSED-001")
@_equation("EQ-LIE-HARM-003")
def _angle_density(angle: float, variance: float) -> float:
    """Return the density of the diffused rotation for an angle in ``[0, pi]``.

    For a large variance the Fourier series is used, for a small one the sum over all
    turns of a normal law; both are the same function.

    References:
        [EQ-DIR-DIFFUSED-001], [EQ-LIE-HARM-003]. No other equation is evaluated.

    """
    if variance > 1.0:
        total = 0.0
        for k in itertools.count():
            decay = math.exp(-0.5 * k * (k + 1) * variance)
            if decay * (2 * k + 1) ** 2 < 1e-18:
                return total
            half = 0.5 * angle
            wave = (
                math.sin((2 * k + 1) * half) / math.sin(half)
                if half > 1e-9
                else 2 * k + 1.0
            )
            total += (2 * k + 1) * decay * wave
    lead = math.exp(0.125 * variance) * math.sqrt(2.0 * math.pi / variance) / variance
    return lead * _angle_sum(angle, variance)


@_equation("EQ-DIR-DIFFUSED-001")
def _angle_sum(angle: float, variance: float) -> float:
    """Return ``sum_k (-1)^k (t - 2 pi k) exp(-(t - 2 pi k)^2 / (2 v)) / sin(t / 2)``.

    References:
        [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

    """
    half = 0.5 * angle
    first = 2.0 if half < 1e-150 else angle / math.sin(half)
    total = first * math.exp(-0.5 * angle * angle / variance)
    for k in range(1, 4):
        turn = 2.0 * math.pi * k
        slope = turn * angle / variance
        if slope < 1.0:
            # Both signs of k together, without cancellation.
            both = 2.0 * math.exp(-0.5 * (turn * turn + angle * angle) / variance)
            wave = math.sinh(slope) / slope if slope else 1.0
            part = both * first * (math.cosh(slope) - turn * turn / variance * wave)
        else:
            near = math.exp(-0.5 * (turn - angle) ** 2 / variance)
            far = math.exp(-0.5 * (turn + angle) ** 2 / variance)
            part = ((angle - turn) * near + (angle + turn) * far) / math.sin(half)
        total += (-1) ** k * part
    return total


@_equation("EQ-DIR-DIFFUSED-001")
def _weight(angle: float, variance: float) -> float:
    """Return the density of the angle itself with respect to its length.

    References:
        [EQ-DIR-DIFFUSED-001]. No other equation is evaluated.

    """
    return _angle_density(angle, variance) * (1.0 - math.cos(angle)) / math.pi


@_equation("EQ-DIR-FISHER-001")
def _direction(vector: Sequence[float]) -> tuple[float, ...]:
    """Return a unit vector with three coordinates.

    References:
        [EQ-DIR-FISHER-001]. No other equation is evaluated.

    """
    size = math.hypot(*vector)
    if len(vector) != 3 or not abs(size - 1.0) < 1e-9:
        raise ValueError("a direction is a unit vector with three coordinates")
    return tuple(v / size for v in vector)


@_equation("EQ-DIR-FISHER-001")
def _davenport(f: Sequence[Sequence[float]]) -> Matrix:
    """Return ``K`` with ``trace(F' R(q)) = q' K q`` for unit quaternions.

    References:
        [EQ-DIR-FISHER-001]. No other equation is evaluated.

    """
    trace = f[0][0] + f[1][1] + f[2][2]
    z = (f[2][1] - f[1][2], f[0][2] - f[2][0], f[1][0] - f[0][1])
    rows: list[tuple[float, ...]] = [(trace, *z)]
    for i in range(3):
        rows.append(
            (z[i], *(f[i][j] + f[j][i] - (trace if i == j else 0.0) for j in range(3)))
        )
    return tuple(rows)


@_equation("EQ-DIR-FISHER-001")
def _from_davenport(k: Sequence[Sequence[float]]) -> Matrix:
    """Return the matrix ``F`` of a symmetric matrix, whose trace does not matter.

    References:
        [EQ-DIR-FISHER-001]. No other equation is evaluated.

    """
    shift = 0.25 * (k[0][0] + k[1][1] + k[2][2] + k[3][3])
    trace = k[0][0] - shift
    z = k[0][1:]
    turn = ((0.0, -z[2], z[1]), (z[2], 0.0, -z[0]), (-z[1], z[0], 0.0))
    return tuple(
        tuple(
            0.5 * (k[i + 1][j + 1] + ((trace - shift) if i == j else 0.0) + turn[i][j])
            for j in range(3)
        )
        for i in range(3)
    )


@_equation("EQ-DIR-FISHER-001")
def _rotation_of_moment(s: Sequence[Sequence[float]]) -> Matrix:
    """Return the mean of the rotation matrix from the mean products of the quaternion.

    References:
        [EQ-DIR-FISHER-001]. No other equation is evaluated.

    """
    w, x, y, z = 0, 1, 2, 3
    return (
        (
            s[w][w] + s[x][x] - s[y][y] - s[z][z],
            2.0 * (s[x][y] - s[w][z]),
            2.0 * (s[x][z] + s[w][y]),
        ),
        (
            2.0 * (s[x][y] + s[w][z]),
            s[w][w] - s[x][x] + s[y][y] - s[z][z],
            2.0 * (s[y][z] - s[w][x]),
        ),
        (
            2.0 * (s[x][z] - s[w][y]),
            2.0 * (s[y][z] + s[w][x]),
            s[w][w] - s[x][x] - s[y][y] + s[z][z],
        ),
    )
