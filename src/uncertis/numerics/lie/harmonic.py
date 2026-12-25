"""Fourier series on the group of rotations.

A function on a circle is a sum of sines and cosines. A function of a rotation is a sum
of the entries of orthogonal matrices ``D_l(g)``, one matrix of size ``2 l + 1`` for
each degree ``l``. In these coordinates problems with densities become matrix products
([EQ-LIE-HARM-001], [EQ-LIE-HARM-002]):

- The law of the product of two independent random rotations is a product of matrices.
- Drift and diffusion of a rotation, for example of a gyroscope, are solved by one
  matrix exponential for each degree, exactly for every time.
- A measurement multiplies the density by a likelihood; the evidence is the first
  coefficient.

So for rotations there are answers without the approximation of small angles. They take
more work than a Kalman filter and are the reference against which the filters of this
library are measured.

Main entry points:
    ``RotationFunction``: a function with coefficients, convolution, evolution and
        products.
    ``rotation_representation``: the matrices ``D_l(g)`` of one rotation.
    ``representation_generators``: the matrices ``U_i`` with
    ``D_l(exp v) = exp(v . U)``.

Assumptions:
    Integrals use the uniform probability measure on the rotations. A density has the
    mean value one with respect to it; the uniform law is the constant one.

Common pitfalls:
    - A narrow density needs many degrees: for a standard deviation of ``s`` radian
      about ``7 / s`` for twelve digits. :meth:`RotationFunction.tail` shows what is
      missing.
    - A truncated series of a density can be slightly negative.

References:
    [EQ-LIE-HARM-001], [EQ-LIE-HARM-002], [EQ-LIE-HARM-003], [EQ-LIE-HARM-004],
    [REF-CHIRIKJIAN-KYATKIN-2000], [REF-KOSTELEC-ROCKMORE-2008].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.numerics.lie.groups import SO3, GroupElement
from uncertis.numerics.linalg import (
    matmul,
    matrix_exponential,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule

__all__ = [
    "RotationFunction",
    "representation_generators",
    "rotation_representation",
]

Matrix = tuple[tuple[float, ...], ...]
# The parts of D_l for a turn about y: the cosine block and the sine block.
Blocks = tuple[list[list[float]], list[list[float]]]

_ROOT_TWO = math.sqrt(2.0)
_LARGEST_DEGREE = 96
_LARGEST_BAND = 99


@dataclass(frozen=True)
class RotationFunction:
    """A function of a rotation as a finite Fourier series.

    ``f(g) = sum_l (2 l + 1) trace(F_l D_l(g))`` with ``F_l`` the mean of
    ``f(g) D_l(g)'``.

    Args:
        coefficients: The matrices ``F_0, F_1, ...`` of the sizes 1, 3, 5, ...

    Raises:
        ValueError: If a matrix has another size.

    References:
        [EQ-LIE-HARM-001], [REF-CHIRIKJIAN-KYATKIN-2000].

    """

    coefficients: tuple[Matrix, ...]

    @_equation("EQ-LIE-HARM-001")
    def __post_init__(self) -> None:
        """Check the sizes.

        References:
            [EQ-LIE-HARM-001]. No equation is evaluated.

        """
        if not self.coefficients:
            raise ValueError("at least the degree zero is needed")
        for degree, matrix in enumerate(self.coefficients):
            size = 2 * degree + 1
            if len(matrix) != size or any(len(row) != size for row in matrix):
                raise ValueError(f"the matrix of the degree {degree} has another size")

    @classmethod
    @_equation("EQ-LIE-HARM-001")
    def uniform(cls, degree: int) -> RotationFunction:
        """Return the density of the uniform law.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        return cls.heat_kernel(math.inf, degree)

    @classmethod
    @_equation("EQ-LIE-HARM-003")
    @_source("REF-CHIRIKJIAN-KYATKIN-2000", where=None, relation="background")
    def heat_kernel(cls, variance: float, degree: int) -> RotationFunction:
        """Return the density of a rotation after a diffusion that prefers no axis.

        Args:
            variance: Variance of the rotation about each axis, if it is small.
            degree: Largest degree.

        References:
            [EQ-LIE-HARM-003], [REF-CHIRIKJIAN-KYATKIN-2000].

        """
        _check_degree(degree)
        if not variance >= 0.0:
            raise ValueError("variance must not be negative")
        parts = []
        for k in range(degree + 1):
            decay = math.exp(-0.5 * k * (k + 1) * variance) if k else 1.0
            size = 2 * k + 1
            parts.append(
                tuple(
                    tuple(decay if i == j else 0.0 for j in range(size))
                    for i in range(size)
                )
            )
        return cls(tuple(parts))

    @classmethod
    @_equation("EQ-LIE-HARM-001")
    @_equation("EQ-LIE-HARM-004")
    @_source("REF-KOSTELEC-ROCKMORE-2008", where=None, relation="background")
    def from_function(
        cls,
        function: Callable[[GroupElement], float],
        degree: int,
        *,
        points: int | None = None,
    ) -> RotationFunction:
        """Return the series of a given function.

        The result is exact if the function is itself a series up to the degree
        ``2 points - degree``.

        Args:
            function: Function of a rotation.
            degree: Largest degree of the result.
            points: Degree of the rule for the integrals; at least ``degree``.

        References:
            [EQ-LIE-HARM-001], [EQ-LIE-HARM-004], [REF-KOSTELEC-ROCKMORE-2008].

        """
        _check_degree(degree)
        band = degree if points is None else points
        if band < degree:
            raise ValueError("points must not be below the degree")
        samples = []
        angles = _circle(band)
        halves = [(math.cos(0.5 * a), math.sin(0.5 * a)) for a in angles]
        for node, _ in _rule(band):
            c, s = math.cos(0.5 * node), math.sin(0.5 * node)
            grid = []
            for ca, sa in halves:
                row = []
                for cg, sg in halves:
                    data = (
                        c * (ca * cg - sa * sg),
                        s * (ca * sg - sa * cg),
                        s * (ca * cg + sa * sg),
                        c * (ca * sg + sa * cg),
                    )
                    row.append(float(function(GroupElement(SO3, data))))
                grid.append(row)
            samples.append(grid)
        return cls(_analysis(samples, degree, band))

    @property
    @_equation("EQ-LIE-HARM-001")
    def degree(self) -> int:
        """Return the largest degree.

        References:
            [EQ-LIE-HARM-001]. No equation is evaluated.

        """
        return len(self.coefficients) - 1

    @_equation("EQ-LIE-HARM-001")
    def at(self, rotation: GroupElement) -> float:
        """Return the value for one rotation.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        matrices = rotation_representation(rotation, self.degree)
        return math.fsum(
            (2 * k + 1)
            * sum(
                sum(map(mul, row, column))
                for row, column in zip(f, zip(*d, strict=True), strict=True)
            )
            for k, (f, d) in enumerate(zip(self.coefficients, matrices, strict=True))
        )

    @property
    @_equation("EQ-LIE-HARM-001")
    def integral(self) -> float:
        """Return the mean value over all rotations; one for a density.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        return self.coefficients[0][0][0]

    @_equation("EQ-LIE-HARM-001")
    def squared_norm(self) -> float:
        """Return the mean value of the square.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        return math.fsum(self._shares())

    @_equation("EQ-LIE-HARM-001")
    def tail(self, last: int = 2) -> float:
        """Return the share of the last degrees in the root of the mean square.

        A small number says that a higher degree would not change much.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        shares = self._shares()
        total = math.fsum(shares)
        return math.sqrt(math.fsum(shares[-last:]) / total) if total else 0.0

    @_equation("EQ-LIE-HARM-001")
    def _shares(self) -> list[float]:
        """Return the part of each degree in the mean square.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        return [
            (2 * k + 1) * sum(sum(map(mul, row, row)) for row in f)
            for k, f in enumerate(self.coefficients)
        ]

    @_equation("EQ-LIE-HARM-001")
    def inner(self, other: RotationFunction) -> float:
        """Return the mean value of the product of two functions.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        return math.fsum(
            (2 * k + 1) * sum(sum(map(mul, a, b)) for a, b in zip(f, h, strict=True))
            for k, (f, h) in enumerate(
                zip(self.coefficients, other.coefficients, strict=False)
            )
        )

    @_equation("EQ-LIE-HARM-002")
    @_source("REF-CHIRIKJIAN-KYATKIN-2000", where=None, relation="background")
    def convolve(self, other: RotationFunction) -> RotationFunction:
        """Return the density of ``g h`` for independent ``g`` and ``h``.

        ``g`` has this density and ``h`` the other one.

        References:
            [EQ-LIE-HARM-002], [REF-CHIRIKJIAN-KYATKIN-2000].

        """
        return RotationFunction(
            tuple(
                matmul(h, f)
                for f, h in zip(self.coefficients, other.coefficients, strict=False)
            )
        )

    @_equation("EQ-LIE-HARM-002")
    def moved(
        self, left: GroupElement | None = None, right: GroupElement | None = None
    ) -> RotationFunction:
        """Return the density of ``left g right`` for fixed rotations.

        References:
            [EQ-LIE-HARM-002]. No other equation is evaluated.

        """
        parts = self.coefficients
        if left is not None:
            turned = rotation_representation(left, self.degree)
            parts = tuple(
                matmul(f, transpose(d)) for f, d in zip(parts, turned, strict=True)
            )
        if right is not None:
            turned = rotation_representation(right, self.degree)
            parts = tuple(
                matmul(transpose(d), f) for f, d in zip(parts, turned, strict=True)
            )
        return RotationFunction(parts)

    @_equation("EQ-LIE-HARM-002")
    def inverted(self) -> RotationFunction:
        """Return the density of the inverse rotation.

        References:
            [EQ-LIE-HARM-002]. No other equation is evaluated.

        """
        return RotationFunction(tuple(transpose(f) for f in self.coefficients))

    @_equation("EQ-LIE-HARM-003")
    @_source("REF-CHIRIKJIAN-KYATKIN-2000", where=None, relation="background")
    def evolved(
        self,
        velocity: Sequence[float],
        diffusion: Sequence[Sequence[float]],
        duration: float,
    ) -> RotationFunction:
        """Return the density after a time with constant angular velocity and noise.

        The rotation obeys ``dg = g (velocity dt + dW)`` with noise of the covariance
        ``diffusion dt`` in the body frame (in the sense of Stratonovich).

        Args:
            velocity: Angular velocity in the body frame.
            diffusion: Symmetric matrix without negative eigenvalues.
            duration: Time that passes.

        Raises:
            ValueError: If an argument is not finite or ``diffusion`` is no covariance.

        References:
            [EQ-LIE-HARM-003], [REF-CHIRIKJIAN-KYATKIN-2000].

        """
        if (
            len(velocity) != 3
            or len(diffusion) != 3
            or any(len(row) != 3 for row in diffusion)
        ):
            raise ValueError("velocity and diffusion belong to three axes")
        finite_entries((*velocity, *diffusion, duration), "the motion")
        if not duration >= 0.0:
            raise ValueError("duration must not be negative")
        spread = max(abs(float(v)) for row in diffusion for v in row)
        if any(
            abs(diffusion[i][j] - diffusion[j][i]) > 1e-12 * spread
            for i in range(3)
            for j in range(i)
        ):
            raise ValueError("diffusion must be symmetric")
        if min(symmetric_eigen(_floats(diffusion))[0]) < -1e-12 * spread:
            raise ValueError("diffusion must not have negative eigenvalues")
        parts = [self.coefficients[0]]
        for k in range(1, self.degree + 1):
            generators = representation_generators(k)
            size = 2 * k + 1
            total = [[0.0] * size for _ in range(size)]
            for w, u in zip(velocity, generators, strict=True):
                _add(total, -w * duration, u)
            for i, j in itertools.product(range(3), repeat=2):
                value = 0.5 * duration * diffusion[i][j]
                if value:
                    _add(total, value, matmul(generators[i], generators[j]))
            turned = _floats(matrix_exponential(total))
            parts.append(matmul(turned, self.coefficients[k]))
        return RotationFunction(tuple(parts))

    @_equation("EQ-LIE-HARM-004")
    @_source("REF-CHIRIKJIAN-KYATKIN-2000", where=None, relation="background")
    def multiplied(
        self,
        function: Callable[[GroupElement], float],
        *,
        points: int | None = None,
    ) -> RotationFunction:
        """Return the product with another function, up to the same degree.

        For a prior density and a likelihood, :attr:`integral` of the result is the
        evidence and :meth:`normalized` the posterior density.

        Args:
            function: The other factor.
            points: Degree of the rule; twice the degree by default.

        References:
            [EQ-LIE-HARM-004], [REF-CHIRIKJIAN-KYATKIN-2000].

        """
        band = 2 * self.degree if points is None else points
        band = max(band, self.degree, 1)
        samples = _synthesis(self.coefficients, band)
        angles = _circle(band)
        halves = [(math.cos(0.5 * a), math.sin(0.5 * a)) for a in angles]
        for (node, _), grid in zip(_rule(band), samples, strict=True):
            c, s = math.cos(0.5 * node), math.sin(0.5 * node)
            for (ca, sa), row in zip(halves, grid, strict=True):
                for i, (cg, sg) in enumerate(halves):
                    data = (
                        c * (ca * cg - sa * sg),
                        s * (ca * sg - sa * cg),
                        s * (ca * cg + sa * sg),
                        c * (ca * sg + sa * cg),
                    )
                    row[i] *= function(GroupElement(SO3, data))
            finite_entries(itertools.chain(*grid), "the values of the function")
        return RotationFunction(_analysis(samples, self.degree, band))

    @_equation("EQ-LIE-HARM-001")
    def normalized(self) -> RotationFunction:
        """Return the function divided by its mean value.

        Raises:
            ValueError: If the mean value is not positive.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        size = self.integral
        if not size > 0.0:
            raise ValueError("the mean value of the function is not positive")
        return RotationFunction(
            tuple(
                tuple(tuple(v / size for v in row) for row in f)
                for f in self.coefficients
            )
        )

    @_equation("EQ-LIE-HARM-001")
    def mean_matrix(self) -> Matrix:
        """Return the mean value of the rotation matrix under this density.

        Raises:
            ValueError: If the series has no degree one.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        if not self.degree:
            raise ValueError("the mean needs the degree one")
        size = self.integral
        f = self.coefficients[1]
        # The degree one is the rotation matrix for the axes in the order y, z, x.
        place = (2, 0, 1)
        return tuple(
            tuple(f[place[j]][place[i]] / size for j in range(3)) for i in range(3)
        )

    @_equation("EQ-LIE-HARM-004")
    def expectation(
        self,
        function: Callable[[GroupElement], Sequence[float]],
        *,
        points: int | None = None,
    ) -> tuple[float, ...]:
        """Return mean values of several functions under this density.

        Args:
            function: Function that returns the values for one rotation.
            points: Degree of the rule; twice the degree by default.

        References:
            [EQ-LIE-HARM-004]. No other equation is evaluated.

        """
        band = max(2 * self.degree if points is None else points, self.degree, 1)
        samples = _synthesis(self.coefficients, band)
        halves = [(math.cos(0.5 * a), math.sin(0.5 * a)) for a in _circle(band)]
        weight = 1.0 / len(halves) ** 2
        sums: list[list[float]] = []
        for (node, share), grid in zip(_rule(band), samples, strict=True):
            c, s = math.cos(0.5 * node), math.sin(0.5 * node)
            part: list[float] = []
            for (ca, sa), row in zip(halves, grid, strict=True):
                for (cg, sg), density in zip(halves, row, strict=True):
                    data = (
                        c * (ca * cg - sa * sg),
                        s * (ca * sg - sa * cg),
                        s * (ca * cg + sa * sg),
                        c * (ca * sg + sa * cg),
                    )
                    values = function(GroupElement(SO3, data))
                    if not part:
                        part = [0.0] * len(values)
                    for i, value in enumerate(values):
                        part[i] += density * value
            finite_entries(part, "the values of the function")
            sums.append([share * weight * v for v in part])
        size = self.integral
        return tuple(math.fsum(column) / size for column in zip(*sums, strict=True))


# --------------------------------------------------------------------------
# The matrices D_l.


@_equation("EQ-LIE-HARM-001")
@_source("REF-KOSTELEC-ROCKMORE-2008", where=None, relation="background")
def rotation_representation(rotation: GroupElement, degree: int) -> tuple[Matrix, ...]:
    """Return the orthogonal matrices ``D_0(g), ..., D_degree(g)`` of one rotation.

    ``D_l(g h) = D_l(g) D_l(h)``. The rows belong to the functions ``sin(m p)`` of the
    longitude ``p`` for ``m = l, ..., 1``, then to the constant, then to ``cos(m p)``
    for ``m = 1, ..., l``. ``D_1`` is the rotation matrix for the axes in the order
    ``y, z, x``.

    References:
        [EQ-LIE-HARM-001], [REF-KOSTELEC-ROCKMORE-2008].

    """
    if rotation.group != SO3:
        raise ValueError("a rotation of the space is needed")
    _check_degree(degree)
    w, x, y, z = rotation.data
    tilt = 2.0 * math.atan2(math.hypot(x, y), math.hypot(w, z))
    total, gap = math.atan2(z, w), math.atan2(x, y)
    first, last = total - gap, total + gap
    result = []
    for k, (even, odd) in enumerate(_tilted(degree, tilt)):
        size = 2 * k + 1
        matrix = [[0.0] * size for _ in range(size)]
        for i in range(k + 1):
            ci, si = math.cos(i * first), math.sin(i * first)
            for j in range(k + 1):
                cj, sj = math.cos(j * last), math.sin(j * last)
                u, v = even[i][j], odd[i][j]
                matrix[k + i][k + j] = u * ci * cj - v * si * sj
                if j:
                    matrix[k + i][k - j] = -u * ci * sj - v * si * cj
                if i:
                    matrix[k - i][k + j] = u * si * cj + v * ci * sj
                if i and j:
                    matrix[k - i][k - j] = -u * si * sj + v * ci * cj
        result.append(tuple(tuple(row) for row in matrix))
    return tuple(result)


@lru_cache(maxsize=2 * _LARGEST_DEGREE)
@_equation("EQ-LIE-HARM-001")
@_source("REF-CHIRIKJIAN-KYATKIN-2000", where=None, relation="background")
def representation_generators(degree: int) -> tuple[Matrix, Matrix, Matrix]:
    """Return ``U_x, U_y, U_z`` with ``D_l(exp(v)) = exp(v_x U_x + v_y U_y + v_z U_z)``.

    References:
        [EQ-LIE-HARM-001], [REF-CHIRIKJIAN-KYATKIN-2000].

    """
    _check_degree(degree)
    size = 2 * degree + 1

    @_equation("EQ-LIE-HARM-001")
    def slope(i: int, j: int) -> float:
        """Return the derivative of the entry ``(i, j)`` of a tilt at the angle zero.

        References:
            [EQ-LIE-HARM-001]. No other equation is evaluated.

        """
        if i == j + 1:
            return -0.5 * math.sqrt((degree - j) * (degree + i))
        if i == j - 1:
            return 0.5 * math.sqrt((degree + j) * (degree - i))
        return 0.0

    even, odd = _in_real_form(slope, degree)
    about_y = [[0.0] * size for _ in range(size)]
    about_z = [[0.0] * size for _ in range(size)]
    for i, j in itertools.product(range(degree + 1), repeat=2):
        about_y[degree + i][degree + j] = even[i][j]
        if i and j:
            about_y[degree - i][degree - j] = odd[i][j]
    for i in range(1, degree + 1):
        about_z[degree - i][degree + i] = float(i)
        about_z[degree + i][degree - i] = -float(i)
    second = tuple(tuple(row) for row in about_y)
    third = tuple(tuple(row) for row in about_z)
    # [y, z] = x.
    first = [list(row) for row in matmul(second, third)]
    _add(first, -1.0, matmul(third, second))
    return tuple(tuple(row) for row in first), second, third


@_equation("EQ-LIE-HARM-005")
@_source("REF-KOSTELEC-ROCKMORE-2008", where=None, relation="background")
def _tilted(degree: int, angle: float) -> list[Blocks]:
    """Return the two blocks of ``D_l`` for a turn about ``y``, for all degrees.

    References:
        [EQ-LIE-HARM-005], [REF-KOSTELEC-ROCKMORE-2008].

    """
    cosine, c, s = math.cos(angle), math.cos(0.5 * angle), math.sin(0.5 * angle)
    count = degree + 1
    # table[l][i][j + l] for i = 0..l and j = -l..l
    table = [[[0.0] * (2 * k + 1) for _ in range(k + 1)] for k in range(count)]
    for i in range(count):
        for j in range(-degree, count):
            low = max(i, abs(j))
            if low == i:
                value = _start(low, j, c, -s)
            elif j > 0:
                value = _start(low, i, c, s)
            else:
                value = _start(low, -i, c, -s)
            before = 0.0
            table[low][i][j + low] = value
            for k in range(low, degree):
                up = math.sqrt(((k + 1) ** 2 - i * i) * ((k + 1) ** 2 - j * j))
                shift = i * j / (k * (k + 1)) if k else 0.0
                following = (2 * k + 1) * (cosine - shift) * value
                if k:
                    down = math.sqrt((k * k - i * i) * (k * k - j * j))
                    following -= down / k * before
                following *= (k + 1) / up
                before, value = value, following
                table[k + 1][i][j + k + 1] = value
    return [_in_real_form(_reader(table[k], k), k) for k in range(count)]


@_equation("EQ-LIE-HARM-005")
def _reader(table: list[list[float]], degree: int) -> Callable[[int, int], float]:
    """Return a function that reads the entry ``d_(ij)`` of a table.

    References:
        [EQ-LIE-HARM-005]. No other equation is evaluated.

    """
    return lambda i, j: table[i][j + degree]


@_equation("EQ-LIE-HARM-005")
@_source("REF-KOSTELEC-ROCKMORE-2008", where=None, relation="background")
def _start(degree: int, order: int, c: float, s: float) -> float:
    """Return ``binomial(2 l, l + m)^(1/2) c^(l + m) s^(l - m)``.

    References:
        [EQ-LIE-HARM-005], [REF-KOSTELEC-ROCKMORE-2008].

    """
    up, down = degree + order, degree - order
    if (up and not c) or (down and not s):
        return 0.0
    size = 0.5 * (
        math.lgamma(2 * degree + 1) - math.lgamma(up + 1) - math.lgamma(down + 1)
    )
    size += (up * math.log(c) if up else 0.0) + (
        down * math.log(abs(s)) if down else 0.0
    )
    sign = -1.0 if s < 0.0 and down % 2 else 1.0
    return sign * math.exp(size) if size > -745.0 else 0.0


@_equation("EQ-LIE-HARM-005")
def _in_real_form(entry: Callable[[int, int], float], degree: int) -> Blocks:
    """Return the cosine and the sine block from the entries ``d_(ij)``.

    References:
        [EQ-LIE-HARM-005]. No other equation is evaluated.

    """
    count = degree + 1
    even = [[0.0] * count for _ in range(count)]
    odd = [[0.0] * count for _ in range(count)]
    even[0][0] = entry(0, 0)
    for i in range(1, count):
        sign = -1.0 if i % 2 else 1.0
        even[0][i] = _ROOT_TWO * sign * entry(0, i)
        even[i][0] = _ROOT_TWO * sign * entry(i, 0)
        for j in range(1, count):
            straight = (-1.0 if (i + j) % 2 else 1.0) * entry(i, j)
            crossed = sign * entry(i, -j)
            even[i][j] = straight + crossed
            odd[i][j] = straight - crossed
    return even, odd


# --------------------------------------------------------------------------
# Sums and integrals on a grid of angles.


@_equation("EQ-LIE-HARM-001")
def _check_degree(degree: int) -> None:
    """Check a degree.

    References:
        [EQ-LIE-HARM-001]. No equation is evaluated.

    """
    if not 0 <= degree <= _LARGEST_DEGREE:
        raise ValueError(f"the degree must be between 0 and {_LARGEST_DEGREE}")


@_equation("EQ-LIE-HARM-004")
def _circle(band: int) -> list[float]:
    """Return equal steps on the circle, enough for the products of two series.

    References:
        [EQ-LIE-HARM-004]. No other equation is evaluated.

    """
    count = 2 * band + 1
    return [2.0 * math.pi * k / count for k in range(count)]


@lru_cache(maxsize=8)
@_equation("EQ-LIE-HARM-004")
def _rule(band: int) -> tuple[tuple[float, float], ...]:
    """Return angles of the tilt with weights that sum to one.

    References:
        [EQ-LIE-HARM-004]. No other equation is evaluated.

    """
    if band > _LARGEST_BAND:
        raise ValueError(
            f"the rule for the integrals ends at the degree {_LARGEST_BAND}"
        )
    nodes, weights = uniform_gauss_rule(band + 1)
    return tuple((math.acos(x), w) for x, w in zip(nodes, weights, strict=True))


@lru_cache(maxsize=4)
@_equation("EQ-LIE-HARM-005")
def _tables(degree: int, band: int) -> tuple[list[Blocks], ...]:
    """Return the blocks of all degrees at the angles of the rule.

    References:
        [EQ-LIE-HARM-005]. No other equation is evaluated.

    """
    return tuple(_tilted(degree, node) for node, _ in _rule(band))


@lru_cache(maxsize=8)
@_equation("EQ-LIE-HARM-004")
def _waves(degree: int, band: int) -> tuple[list[list[float]], list[list[float]]]:
    """Return cosines and sines of the multiples of the angles of the circle.

    References:
        [EQ-LIE-HARM-004]. No other equation is evaluated.

    """
    count = 2 * band + 1
    basic = [2.0 * math.pi * k / count for k in range(count)]
    cosines = [
        [math.cos(basic[i * k % count]) for k in range(count)]
        for i in range(degree + 1)
    ]
    sines = [
        [math.sin(basic[i * k % count]) for k in range(count)]
        for i in range(degree + 1)
    ]
    return cosines, sines


@_equation("EQ-LIE-HARM-004")
@_source("REF-KOSTELEC-ROCKMORE-2008", where=None, relation="background")
def _analysis(
    samples: Sequence[Sequence[Sequence[float]]], degree: int, band: int
) -> tuple[Matrix, ...]:
    """Return the coefficients from the values on the grid.

    References:
        [EQ-LIE-HARM-004], [REF-KOSTELEC-ROCKMORE-2008].

    """
    cosines, sines = _waves(degree, band)
    count = 2 * band + 1
    parts = [[[0.0] * (2 * k + 1) for _ in range(2 * k + 1)] for k in range(degree + 1)]
    for grid, blocks, (_, share) in zip(
        samples, _tables(degree, band), _rule(band), strict=True
    ):
        weight = share / count**2
        columns = list(zip(*grid, strict=True))
        # Sums over the first angle, then over the last one.
        by_cos = [[sum(map(mul, c, column)) for column in columns] for c in cosines]
        by_sin = [[sum(map(mul, s, column)) for column in columns] for s in sines]
        cc = [[weight * sum(map(mul, row, c)) for c in cosines] for row in by_cos]
        cs = [[weight * sum(map(mul, row, s)) for s in sines] for row in by_cos]
        sc = [[weight * sum(map(mul, row, c)) for c in cosines] for row in by_sin]
        ss = [[weight * sum(map(mul, row, s)) for s in sines] for row in by_sin]
        for k, (even, odd) in enumerate(blocks):
            target = parts[k]
            for i in range(k + 1):
                for j in range(k + 1):
                    u, v = even[i][j], odd[i][j]
                    target[k + j][k + i] += u * cc[i][j] - v * ss[i][j]
                    if j:
                        target[k - j][k + i] -= u * cs[i][j] + v * sc[i][j]
                    if i:
                        target[k + j][k - i] += u * sc[i][j] + v * cs[i][j]
                    if i and j:
                        target[k - j][k - i] += v * cc[i][j] - u * ss[i][j]
    return tuple(tuple(tuple(row) for row in part) for part in parts)


@_equation("EQ-LIE-HARM-004")
@_source("REF-KOSTELEC-ROCKMORE-2008", where=None, relation="background")
def _synthesis(coefficients: Sequence[Matrix], band: int) -> list[list[list[float]]]:
    """Return the values of a series on the grid.

    References:
        [EQ-LIE-HARM-004], [REF-KOSTELEC-ROCKMORE-2008].

    """
    degree = len(coefficients) - 1
    cosines, sines = _waves(degree, band)
    along_cos = list(zip(*cosines, strict=True))
    along_sin = list(zip(*sines, strict=True))
    size = degree + 1
    result = []
    for blocks in _tables(degree, band):
        cc = [[0.0] * size for _ in range(size)]
        cs = [[0.0] * size for _ in range(size)]
        sc = [[0.0] * size for _ in range(size)]
        ss = [[0.0] * size for _ in range(size)]
        for k, (even, odd) in enumerate(blocks):
            f = coefficients[k]
            scale = 2 * k + 1
            for i in range(k + 1):
                for j in range(k + 1):
                    u, v = scale * even[i][j], scale * odd[i][j]
                    a = f[k + j][k + i]
                    b = f[k - j][k + i] if j else 0.0
                    c = f[k + j][k - i] if i else 0.0
                    d = f[k - j][k - i] if i and j else 0.0
                    cc[i][j] += u * a + v * d
                    ss[i][j] -= v * a + u * d
                    cs[i][j] += v * c - u * b
                    sc[i][j] += u * c - v * b
        # Rows: first angle; columns: last angle.
        upper = [
            [
                sum(map(mul, x, column)) + sum(map(mul, y, other))
                for column, other in zip(
                    zip(*cc, strict=True), zip(*sc, strict=True), strict=True
                )
            ]
            for x, y in zip(along_cos, along_sin, strict=True)
        ]
        lower = [
            [
                sum(map(mul, x, column)) + sum(map(mul, y, other))
                for column, other in zip(
                    zip(*cs, strict=True), zip(*ss, strict=True), strict=True
                )
            ]
            for x, y in zip(along_cos, along_sin, strict=True)
        ]
        result.append(
            [
                [
                    sum(map(mul, x, row)) + sum(map(mul, y, other))
                    for x, y in zip(along_cos, along_sin, strict=True)
                ]
                for row, other in zip(upper, lower, strict=True)
            ]
        )
    return result


@_equation("EQ-LIE-HARM-003")
def _floats(matrix: Sequence[Sequence[Any]]) -> Matrix:
    """Return a matrix of floats.

    References:
        [EQ-LIE-HARM-003]. No equation is evaluated.

    """
    return tuple(tuple(float(v) for v in row) for row in matrix)


@_equation("EQ-LIE-HARM-003")
def _add(target: list[list[float]], factor: float, matrix: Any) -> None:
    """Add a multiple of a matrix in place.

    References:
        [EQ-LIE-HARM-003]. No other equation is evaluated.

    """
    for row, other in zip(target, matrix, strict=True):
        for j, value in enumerate(other):
            row[j] += factor * value
