"""Symmetric cones: the algebra that an interior-point method needs.

Three cones cover linear, second-order and semidefinite programs: the nonnegative
half line, the second-order cone ``|x_1| <= x_0`` and the positive semidefinite
matrices. For each of them this module gives the Jordan product, the scaling of
Nesterov and Todd, which maps a pair ``(s, z)`` to one common point
([EQ-OPT-CONE-001]), and the length of the longest step inside the cone.

A symmetric matrix of size ``n`` is stored as the vector of its lower triangle,
column by column, with the factor ``sqrt(2)`` on the entries off the diagonal, so
that the scalar product of vectors is the trace of the product of matrices.

Main entry points:
    ``Cone``: kind and size.
    ``matrix_to_vector``, ``vector_to_matrix``: symmetric matrices.

Assumptions:
    Points in the interior of the cone where a scaling is formed.

Common pitfalls:
    - The dimension of a semidefinite cone of size ``n`` is ``n (n + 1)/2``.

References:
    [EQ-OPT-CONE-001], [REF-NESTEROV-TODD-1998], [REF-BOYD-VANDENBERGHE-2004].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul
from typing import Final, Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.numerics.linalg import symmetric_eigen

__all__ = ["Cone", "matrix_to_vector", "vector_to_matrix"]

Vector = list[float]
Table = list[list[float]]

_ROOT: Final = math.sqrt(2.0)


@_equation("EQ-OPT-CONE-001")
def matrix_to_vector(matrix: Sequence[Sequence[float]]) -> Vector:
    """Return a symmetric matrix as a vector with the same scalar product.

    References:
        [EQ-OPT-CONE-001]. Entries off the diagonal get the factor ``sqrt(2)``.

    """
    n = len(matrix)
    return [
        float(matrix[i][j]) if i == j else _ROOT * float(matrix[i][j])
        for j in range(n)
        for i in range(j, n)
    ]


@_equation("EQ-OPT-CONE-001")
def vector_to_matrix(vector: Sequence[float]) -> Table:
    """Return the symmetric matrix of a vector.

    Raises:
        ValueError: If the length is not ``n (n + 1)/2``.

    References:
        [EQ-OPT-CONE-001]. The inverse of ``matrix_to_vector``.

    """
    n = (math.isqrt(8 * len(vector) + 1) - 1) // 2
    if n * (n + 1) // 2 != len(vector):
        raise ValueError("the length is not that of a symmetric matrix")
    table = [[0.0] * n for _ in range(n)]
    k = 0
    for j in range(n):
        table[j][j] = float(vector[k])
        k += 1
        for i in range(j + 1, n):
            table[i][j] = table[j][i] = float(vector[k]) / _ROOT
            k += 1
    return table


@dataclass(frozen=True, slots=True)
class Cone:
    """One factor of a product of cones.

    Attributes:
        kind: ``"nonnegative"``, ``"second_order"`` or ``"semidefinite"``.
        size: Length of the vector for the first two kinds, number of rows of the
            matrix for the last one.

    References:
        [EQ-OPT-CONE-001], [REF-BOYD-VANDENBERGHE-2004].

    """

    kind: Literal["nonnegative", "second_order", "semidefinite"]
    size: int

    @_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
    def __post_init__(self) -> None:
        """Check kind and size.

        Raises:
            ValueError: If one of them is unknown.

        References:
            [REF-BOYD-VANDENBERGHE-2004]. No equation is evaluated.

        """
        if self.kind not in ("nonnegative", "second_order", "semidefinite"):
            raise ValueError(
                "kind must be 'nonnegative', 'second_order' or 'semidefinite'"
            )
        integer_at_least(self.size, "size")

    @property
    @_equation("EQ-OPT-CONE-001")
    def dimension(self) -> int:
        """Return the number of entries of a vector in the cone.

        References:
            [EQ-OPT-CONE-001]. No equation is evaluated.

        """
        if self.kind == "semidefinite":
            return self.size * (self.size + 1) // 2
        return self.size

    @property
    @_equation("EQ-OPT-CONE-001")
    def degree(self) -> int:
        """Return the rank of the cone, the value of ``e'e`` in its algebra.

        References:
            [EQ-OPT-CONE-001]. No equation is evaluated.

        """
        return 1 if self.kind == "second_order" else self.size

    @_equation("EQ-OPT-CONE-001")
    def unit(self) -> Vector:
        """Return the unit element of the algebra.

        References:
            [EQ-OPT-CONE-001]. Ones, the first axis or the unit matrix.

        """
        if self.kind == "nonnegative":
            return [1.0] * self.size
        if self.kind == "second_order":
            return [1.0, *([0.0] * (self.size - 1))]
        return [float(i == j) for j in range(self.size) for i in range(j, self.size)]

    @_equation("EQ-OPT-CONE-001")
    def depth(self, x: Sequence[float]) -> float:
        """Return the largest ``t`` for which ``x - t e`` lies in the cone.

        The value is positive inside and negative outside of the cone.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-OPT-CONE-001]. The smallest eigenvalue in the algebra.

        """
        finite_entries(x, "x")
        if self.kind == "nonnegative":
            return min(x)
        if self.kind == "second_order":
            return x[0] - math.sqrt(math.fsum(v * v for v in x[1:]))
        return min(_spectrum(vector_to_matrix(x))[0])

    @_equation("EQ-OPT-CONE-001")
    def scaling(self, s: Sequence[float], z: Sequence[float]) -> Scaling:
        """Return the scaling of Nesterov and Todd for a pair of interior points.

        Raises:
            ArithmeticError: If a point does not lie in the interior.

        References:
            [EQ-OPT-CONE-001]. ``W z = W^(-T) s``.

        """
        if self.kind == "nonnegative":
            return _LinearScaling(s, z)
        if self.kind == "second_order":
            return _ConicScaling(s, z)
        return _MatrixScaling(s, z)


class Scaling:
    """A linear map ``W`` with ``W z = W^(-T) s``; the common value is ``point``.

    References:
        [EQ-OPT-CONE-001], [REF-NESTEROV-TODD-1998].

    """

    __slots__ = ("point",)

    point: Vector

    @_equation("EQ-OPT-CONE-001")
    def forward(self, x: Sequence[float]) -> Vector:
        """Return ``W x``.

        References:
            [EQ-OPT-CONE-001]. The map is applied.

        """
        raise NotImplementedError

    @_equation("EQ-OPT-CONE-001")
    def turned(self, x: Sequence[float]) -> Vector:
        """Return ``W' x``.

        References:
            [EQ-OPT-CONE-001]. The transposed map is applied.

        """
        raise NotImplementedError

    @_equation("EQ-OPT-CONE-001")
    def dual(self, x: Sequence[float]) -> Vector:
        """Return ``W^(-T) x``.

        References:
            [EQ-OPT-CONE-001]. The inverse of the transposed map is applied.

        """
        raise NotImplementedError

    @_equation("EQ-OPT-CONE-001")
    def restored(self, x: Sequence[float]) -> Vector:
        """Return ``W^(-1) x``.

        References:
            [EQ-OPT-CONE-001]. The inverse map is applied.

        """
        return self.dual(x)

    @_equation("EQ-OPT-CONE-001")
    def product(self, x: Sequence[float], y: Sequence[float]) -> Vector:
        """Return the Jordan product of two scaled vectors.

        References:
            [EQ-OPT-CONE-001]. The product of the algebra.

        """
        raise NotImplementedError

    @_equation("EQ-OPT-CONE-001")
    def quotient(self, x: Sequence[float]) -> Vector:
        """Return the ``y`` whose product with ``point`` is ``x``.

        References:
            [EQ-OPT-CONE-001]. A linear system of the algebra is solved.

        """
        raise NotImplementedError

    @_equation("EQ-OPT-CONE-001")
    def reach(self, d: Sequence[float]) -> float:
        """Return the largest step ``t`` with ``point + t d`` in the cone.

        References:
            [EQ-OPT-CONE-001]. The result may be infinite.

        """
        raise NotImplementedError


class _LinearScaling(Scaling):
    """The scaling of the nonnegative orthant.

    References:
        [EQ-OPT-CONE-001].

    """

    __slots__ = ("factors",)

    @_equation("EQ-OPT-CONE-001")
    def __init__(self, s: Sequence[float], z: Sequence[float]) -> None:
        """Form ``sqrt(s/z)`` and ``sqrt(s z)``.

        References:
            [EQ-OPT-CONE-001]. Each entry has its own factor.

        """
        if min(s) <= 0.0 or min(z) <= 0.0:
            raise ArithmeticError("a point left the cone")
        self.factors = [math.sqrt(a / b) for a, b in zip(s, z, strict=True)]
        self.point = [math.sqrt(a) * math.sqrt(b) for a, b in zip(s, z, strict=True)]

    @_equation("EQ-OPT-CONE-001")
    def forward(self, x: Sequence[float]) -> Vector:
        """Return ``W x``.

        References:
            [EQ-OPT-CONE-001]. Entries are multiplied.

        """
        return list(map(mul, self.factors, x))

    turned = forward

    @_equation("EQ-OPT-CONE-001")
    def dual(self, x: Sequence[float]) -> Vector:
        """Return ``W^(-T) x``.

        References:
            [EQ-OPT-CONE-001]. Entries are divided.

        """
        return [v / w for v, w in zip(x, self.factors, strict=True)]

    @_equation("EQ-OPT-CONE-001")
    def product(self, x: Sequence[float], y: Sequence[float]) -> Vector:
        """Return the product of the entries.

        References:
            [EQ-OPT-CONE-001]. The algebra is that of the numbers.

        """
        return list(map(mul, x, y))

    @_equation("EQ-OPT-CONE-001")
    def quotient(self, x: Sequence[float]) -> Vector:
        """Return ``x`` divided by the common point.

        References:
            [EQ-OPT-CONE-001]. Entries are divided.

        """
        return [v / w for v, w in zip(x, self.point, strict=True)]

    @_equation("EQ-OPT-CONE-001")
    def reach(self, d: Sequence[float]) -> float:
        """Return the longest step.

        References:
            [EQ-OPT-CONE-001]. The first entry that reaches zero decides.

        """
        return min(
            (-p / v for p, v in zip(self.point, d, strict=True) if v < 0.0),
            default=math.inf,
        )


@_equation("EQ-OPT-CONE-001")
def _bent(x: Sequence[float]) -> float:
    """Return ``sqrt(x_0^2 - |x_1|^2)`` of a point inside the cone.

    Raises:
        ArithmeticError: If the point lies outside.

    References:
        [EQ-OPT-CONE-001]. The factored form avoids cancellation.

    """
    size = math.sqrt(math.fsum(v * v for v in x[1:]))
    below = (x[0] - size) * (x[0] + size)
    if not below > 0.0 or x[0] <= 0.0:
        raise ArithmeticError("a point left the cone")
    return math.sqrt(below)


class _ConicScaling(Scaling):
    """The scaling of a second-order cone.

    ``W = b (2 v v' - J)`` with ``J = diag(1, -1, ..., -1)`` is symmetric.

    References:
        [EQ-OPT-CONE-001].

    """

    __slots__ = ("ratio", "vector")

    @_equation("EQ-OPT-CONE-001")
    def __init__(self, s: Sequence[float], z: Sequence[float]) -> None:
        """Form ``b``, ``v`` and the common point.

        References:
            [EQ-OPT-CONE-001]. ``v`` halves the hyperbolic angle.

        """
        a, b = _bent(s), _bent(z)
        self.ratio = math.sqrt(a / b)
        p = [v / a for v in s]
        q = [v / b for v in z]
        gamma = math.sqrt(0.5 * (1.0 + math.fsum(map(mul, p, q))))
        middle = [
            (p[0] + q[0]) / (2.0 * gamma),
            *((u - v) / (2.0 * gamma) for u, v in zip(p[1:], q[1:], strict=True)),
        ]
        half = math.sqrt(2.0 * (middle[0] + 1.0))
        self.vector = [(middle[0] + 1.0) / half, *(v / half for v in middle[1:])]
        self.point = self.forward(z)

    @_equation("EQ-OPT-CONE-001")
    def forward(self, x: Sequence[float]) -> Vector:
        """Return ``W x``.

        References:
            [EQ-OPT-CONE-001]. A hyperbolic reflection is applied.

        """
        v = self.vector
        size = 2.0 * math.fsum(map(mul, v, x))
        b = self.ratio
        return [
            b * (size * v[0] - x[0]),
            *(b * (size * p + q) for p, q in zip(v[1:], x[1:], strict=True)),
        ]

    turned = forward

    @_equation("EQ-OPT-CONE-001")
    def dual(self, x: Sequence[float]) -> Vector:
        """Return ``W^(-T) x``.

        References:
            [EQ-OPT-CONE-001]. ``W^(-1) = (2 J v v'J - J)/b``.

        """
        v = self.vector
        size = 2.0 * (v[0] * x[0] - math.fsum(map(mul, v[1:], x[1:])))
        b = self.ratio
        return [
            (size * v[0] - x[0]) / b,
            *((q - size * p) / b for p, q in zip(v[1:], x[1:], strict=True)),
        ]

    @_equation("EQ-OPT-CONE-001")
    def product(self, x: Sequence[float], y: Sequence[float]) -> Vector:
        """Return ``(x'y, x_0 y_1 + y_0 x_1)``.

        References:
            [EQ-OPT-CONE-001]. The product of the spin algebra.

        """
        return [
            math.fsum(map(mul, x, y)),
            *(x[0] * b + y[0] * a for a, b in zip(x[1:], y[1:], strict=True)),
        ]

    @_equation("EQ-OPT-CONE-001")
    def quotient(self, x: Sequence[float]) -> Vector:
        """Return the ``y`` whose product with the common point is ``x``.

        References:
            [EQ-OPT-CONE-001]. An arrow matrix is inverted.

        """
        p = self.point
        size = math.sqrt(math.fsum(v * v for v in p[1:]))
        below = (p[0] - size) * (p[0] + size)
        first = (p[0] * x[0] - math.fsum(map(mul, p[1:], x[1:]))) / below
        return [
            first,
            *((b - first * a) / p[0] for a, b in zip(p[1:], x[1:], strict=True)),
        ]

    @_equation("EQ-OPT-CONE-001")
    def reach(self, d: Sequence[float]) -> float:
        """Return the longest step.

        References:
            [EQ-OPT-CONE-001]. The first positive root of a quadratic equation.

        """
        p = self.point
        a = d[0] * d[0] - math.fsum(v * v for v in d[1:])
        b = p[0] * d[0] - math.fsum(map(mul, p[1:], d[1:]))
        c = _bent(p) ** 2
        bend = b * b - a * c
        if a >= 0.0 and (b >= 0.0 or bend < 0.0) and d[0] >= 0.0:
            return math.inf
        # a t^2 + 2 b t + c = 0 with c > 0, in the form without cancellation.
        root = math.sqrt(max(bend, 0.0))
        found = [
            t
            for t in (
                (c / (-b + root)) if -b + root else math.inf,
                (c / (-b - root)) if -b - root else math.inf,
            )
            if t > 0.0
        ]
        return min(found, default=math.inf)


@_equation("EQ-OPT-CONE-001")
def _spectrum(a: Sequence[Sequence[float]]) -> tuple[Sequence[float], Table]:
    """Return eigenvalues in ascending order and eigenvectors as columns.

    References:
        [EQ-OPT-CONE-001]. No equation of its own is evaluated.

    """
    values, vectors = symmetric_eigen(tuple(map(tuple, a)))
    return values, [list(row) for row in vectors]


@_equation("EQ-OPT-CONE-001")
def _triangle(a: Table) -> Table:
    """Return the Cholesky factor of a positive definite matrix.

    Raises:
        ArithmeticError: If a pivot is not positive.

    References:
        [EQ-OPT-CONE-001]. The factor of Cholesky.

    """
    lower: Table = []
    for i, row in enumerate(a):
        line: Vector = []
        for j in range(i):
            line.append((row[j] - math.fsum(map(mul, line, lower[j]))) / lower[j][j])
        left = row[i] - math.fsum(v * v for v in line)
        if not left > 0.0:
            raise ArithmeticError("a point left the cone")
        line.append(math.sqrt(left))
        lower.append(line)
    return lower


@_equation("EQ-OPT-CONE-001")
def _product(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Table:
    """Return the product of two matrices.

    References:
        [EQ-OPT-CONE-001]. No equation of its own is evaluated.

    """
    columns = list(zip(*b, strict=True))
    return [[sum(map(mul, row, c)) for c in columns] for row in a]


class _MatrixScaling(Scaling):
    """The scaling of the positive semidefinite matrices.

    With ``S = L_1 L_1'``, ``Z = L_2 L_2'`` and ``L_2'L_1 = U D V'`` the matrix
    ``R = L_1 V D^(-1/2)`` gives ``R^(-1) S R^(-T) = R'Z R = D``; ``W`` maps ``X``
    to ``R'X R``.

    References:
        [EQ-OPT-CONE-001].

    """

    __slots__ = ("inverse", "right", "roots")

    @_equation("EQ-OPT-CONE-001")
    def __init__(self, s: Sequence[float], z: Sequence[float]) -> None:
        """Form ``R``, its inverse and the diagonal ``D``.

        References:
            [EQ-OPT-CONE-001]. The right singular vectors come from the
            eigenvectors of ``L_1'Z L_1``.

        """
        first = _triangle(vector_to_matrix(s))
        n = len(first)
        full = [[*row, *([0.0] * (n - len(row)))] for row in first]
        middle = _product(
            list(zip(*full, strict=True)), _product(vector_to_matrix(z), full)
        )
        middle = [
            [0.5 * (middle[i][j] + middle[j][i]) for j in range(n)] for i in range(n)
        ]
        values, columns = _spectrum(middle)
        if min(values) <= 0.0:
            raise ArithmeticError("a point left the cone")
        self.roots = [math.sqrt(v) for v in values]
        weights = [1.0 / math.sqrt(r) for r in self.roots]
        self.right = _product(
            full,
            [[v * w for v, w in zip(row, weights, strict=True)] for row in columns],
        )
        # R^(-1) = D^(1/2) V'L_1^(-1).
        inverse: Table = []
        for i in range(n):
            line = [float(i == j) for j in range(n)]
            for k in range(i):
                factor = first[i][k]
                if factor:
                    line = [
                        a - factor * b for a, b in zip(line, inverse[k], strict=True)
                    ]
            inverse.append([v / first[i][i] for v in line])
        self.inverse = [
            [math.sqrt(r) * v for v in row]
            for r, row in zip(
                self.roots,
                _product(list(zip(*columns, strict=True)), inverse),
                strict=True,
            )
        ]
        self.point = matrix_to_vector(
            [[r if i == j else 0.0 for j in range(n)] for i, r in enumerate(self.roots)]
        )

    @_equation("EQ-OPT-CONE-001")
    def _between(self, left: Table, x: Sequence[float]) -> Vector:
        """Return ``A X A'`` as a vector.

        References:
            [EQ-OPT-CONE-001]. Two products are formed.

        """
        half = _product(left, vector_to_matrix(x))
        n = len(left)
        out: Vector = []
        for j in range(n):
            other = left[j]
            out.append(sum(map(mul, half[j], other)))
            out += [_ROOT * sum(map(mul, half[i], other)) for i in range(j + 1, n)]
        return out

    @_equation("EQ-OPT-CONE-001")
    def forward(self, x: Sequence[float]) -> Vector:
        """Return ``R'X R``.

        References:
            [EQ-OPT-CONE-001]. The map is applied.

        """
        return self._between([list(row) for row in zip(*self.right, strict=True)], x)

    @_equation("EQ-OPT-CONE-001")
    def turned(self, x: Sequence[float]) -> Vector:
        """Return ``R X R'``.

        References:
            [EQ-OPT-CONE-001]. The transposed map is applied.

        """
        return self._between(self.right, x)

    @_equation("EQ-OPT-CONE-001")
    def dual(self, x: Sequence[float]) -> Vector:
        """Return ``R^(-1) X R^(-T)``.

        References:
            [EQ-OPT-CONE-001]. The inverse of the transposed map is applied.

        """
        return self._between(self.inverse, x)

    @_equation("EQ-OPT-CONE-001")
    def restored(self, x: Sequence[float]) -> Vector:
        """Return ``R^(-T) X R^(-1)``.

        References:
            [EQ-OPT-CONE-001]. The inverse map is applied.

        """
        return self._between([list(row) for row in zip(*self.inverse, strict=True)], x)

    @_equation("EQ-OPT-CONE-001")
    def product(self, x: Sequence[float], y: Sequence[float]) -> Vector:
        """Return ``(X Y + Y X)/2``.

        References:
            [EQ-OPT-CONE-001]. The product of the matrix algebra.

        """
        a = _product(vector_to_matrix(x), vector_to_matrix(y))
        n = len(a)
        return matrix_to_vector(
            [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]
        )

    @_equation("EQ-OPT-CONE-001")
    def quotient(self, x: Sequence[float]) -> Vector:
        """Return ``2 X_ij / (d_i + d_j)``.

        References:
            [EQ-OPT-CONE-001]. The common point is diagonal.

        """
        d = self.roots
        n = len(d)
        pairs = ((i, j) for j in range(n) for i in range(j, n))
        return [2.0 * v / (d[i] + d[j]) for v, (i, j) in zip(x, pairs, strict=True)]

    @_equation("EQ-OPT-CONE-001")
    def reach(self, d: Sequence[float]) -> float:
        """Return the longest step.

        References:
            [EQ-OPT-CONE-001]. The smallest eigenvalue of ``D^(-1/2) X D^(-1/2)``
            decides.

        """
        a = vector_to_matrix(d)
        w = [1.0 / math.sqrt(r) for r in self.roots]
        low = min(
            _spectrum(
                [
                    [v * p * q for v, q in zip(row, w, strict=True)]
                    for row, p in zip(a, w, strict=True)
                ]
            )[0]
        )
        return -1.0 / low if low < 0.0 else math.inf
