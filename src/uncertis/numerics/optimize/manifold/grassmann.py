"""Subspaces as points of a manifold.

Which space do the first three motions of a structure span? The question has one answer
for every choice of a basis, so the space is the object and a basis only describes it.
Spaces of one dimension form a manifold ([EQ-OPT-GRASS-001]): there is a shortest way
between two of them, a distance made of the angles between them, and a mean value. A
matrix with orthonormal columns stands for the space of its columns.

Main entry points:
    ``Grassmann``: spaces of dimension ``p`` in ``n`` dimensions. It works with all
        Riemannian optimizers of this package, for functions that depend on the space
        and not on the basis.

Assumptions:
    Points are ``n x p`` matrices with orthonormal columns, stored row by row like
    those of :class:`~uncertis.numerics.optimize.manifold.embedded.Stiefel`.

Common pitfalls:
    - Two matrices can describe one space. Compare with ``distance``, not entry by
      entry.
    - If one angle is a right one, there is more than one shortest way. ``logarithm``
      refuses this case.

References:
    [EQ-OPT-GRASS-001], [EQ-OPT-GRASS-002], [EQ-OPT-GRASS-003],
    [REF-EDELMAN-ARIAS-SMITH-1998].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    matmul,
    singular_value_decomposition,
)
from uncertis.numerics.optimize.manifold.embedded import (
    _DEFAULT_TOLERANCE,
    Stiefel,
    _checked,
    _EmbeddedBase,
    _flatten,
    _frobenius,
    _positive_int,
    _raise_if_over,
    _to_matrix,
    _tolerance,
    _transpose,
)

__all__ = ["Grassmann"]


class Grassmann(_EmbeddedBase):
    """The manifold of all ``p``-dimensional subspaces of ``n`` dimensions.

    Args:
        rows: ``n``.
        columns: ``p`` with ``1 <= p <= n``.
        tolerance: Default tolerance of the checks.

    References:
        [EQ-OPT-GRASS-001], [REF-EDELMAN-ARIAS-SMITH-1998].

    """

    @_equation("EQ-OPT-GRASS-001")
    def __init__(
        self, rows: int, columns: int, *, tolerance: float = _DEFAULT_TOLERANCE
    ) -> None:
        """Create the manifold.

        References:
            [EQ-OPT-GRASS-001]. The dimension is ``p (n - p)``.

        """
        n = _positive_int(rows, "rows", 1)
        p = _positive_int(columns, "columns", 1)
        if p > n:
            raise ValueError("columns must not exceed rows")
        self._frames = Stiefel(n, p, tolerance=tolerance)
        self._n, self._p = n, p
        self._name = "grassmann"
        self._ambient = n * p
        self._dimension = p * (n - p)
        self._tolerance = _tolerance(tolerance, _DEFAULT_TOLERANCE)

    @property
    @_equation("EQ-OPT-GRASS-001")
    def shape(self) -> tuple[int, int]:
        """Return ``(n, p)``.

        References:
            [EQ-OPT-GRASS-001]. No equation is evaluated.

        """
        return self._n, self._p

    @_equation("EQ-OPT-GRASS-001")
    def as_matrix(self, x: Sequence[float]) -> Matrix:
        """Return the matrix of a flat point or vector.

        References:
            [EQ-OPT-GRASS-001]. No equation is evaluated.

        """
        return _to_matrix(self._point(x), self._n, self._p)

    @_equation("EQ-OPT-GRASS-001")
    def spanned(self, columns: Sequence[Sequence[float]]) -> Vector:
        """Return the point for the space that some columns span.

        Raises:
            ValueError: If the columns do not span ``p`` dimensions.

        References:
            [EQ-OPT-GRASS-001]. The left singular vectors.

        """
        if len(columns) != self._p or any(len(c) != self._n for c in columns):
            raise ValueError("p columns with n entries are needed")
        finite_entries(columns, "the columns")
        sizes = [math.hypot(*c) for c in columns]
        if min(sizes) <= 0.0 or not math.isfinite(max(sizes)):
            raise ValueError("the columns must be finite and not zero")
        rows = tuple(
            tuple(c[i] / s for c, s in zip(columns, sizes, strict=True))
            for i in range(self._n)
        )
        parts = singular_value_decomposition(rows)
        if min(parts.singular_values) <= 1e-12 * max(parts.singular_values):
            raise ValueError("the columns do not span a space of dimension p")
        return _flatten(tuple(tuple(row[: self._p]) for row in parts.u))

    @_equation("EQ-OPT-GRASS-001")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return ``|X'X - 1|``; raise if it exceeds the tolerance.

        References:
            [EQ-OPT-GRASS-001]. The check of a matrix with orthonormal columns.

        """
        return self._frames.check_point(x, tolerance=tolerance)

    @_equation("EQ-OPT-GRASS-001")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return ``|X'V| / (1 + |V|)``; raise if it exceeds the tolerance.

        References:
            [EQ-OPT-GRASS-001]. A direction in the space itself changes nothing.

        """
        self.check_point(x, tolerance=tolerance)
        vm = _to_matrix(_checked(v, self._ambient, "v"), self._n, self._p)
        inside = matmul(_transpose(self.as_matrix(x)), vm)
        return _raise_if_over(
            "vector is not tangent to the space of subspaces",
            _frobenius(inside) / (1.0 + _frobenius(vm)),
            _tolerance(tolerance, self._tolerance),
        )

    @_equation("EQ-OPT-GRASS-001")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return ``Z - X X'Z``.

        References:
            [EQ-OPT-GRASS-001]. The part outside of the space.

        """
        xm = self.as_matrix(x)
        return _flatten(
            _outside(xm, _to_matrix(_checked(z, self._ambient, "z"), self._n, self._p))
        )

    @_equation("EQ-OPT-GRASS-001")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return orthonormal columns that span the space of ``X + V``.

        References:
            [EQ-OPT-GRASS-001]. The retraction of the matrices.

        """
        return self._frames.retract(x, v)

    @_equation("EQ-OPT-GRASS-001")
    @_source("REF-EDELMAN-ARIAS-SMITH-1998", where=None, relation="background")
    def exponential(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the end of the shortest way that starts with the velocity ``V``.

        References:
            [EQ-OPT-GRASS-001], [REF-EDELMAN-ARIAS-SMITH-1998].
            ``X W cos(S) W' + U sin(S) W'`` for ``V = U S W'``.

        """
        xm = self.as_matrix(x)
        vm = _to_matrix(_checked(v, self._ambient, "v"), self._n, self._p)
        parts = singular_value_decomposition(_outside(xm, vm))
        p = self._p
        turn = tuple(tuple(row[:p]) for row in parts.v)
        along = matmul(xm, turn)
        found = tuple(
            tuple(
                math.fsum(
                    (a[k] * math.cos(s) + u[k] * math.sin(s)) * w[k]
                    for k, s in enumerate(parts.singular_values[:p])
                )
                for w in turn
            )
            for a, u in zip(along, parts.u, strict=True)
        )
        return self._frames.retract(_flatten(found), (0.0,) * self._ambient)

    @_equation("EQ-OPT-GRASS-002")
    @_source("REF-EDELMAN-ARIAS-SMITH-1998", where=None, relation="background")
    def logarithm(self, x: Sequence[float], y: Sequence[float]) -> Vector:
        """Return the velocity of the shortest way from one space to another.

        Raises:
            ValueError: If a direction of one space is orthogonal to the other space,
                because then the shortest way is not unique.

        References:
            [EQ-OPT-GRASS-002], [REF-EDELMAN-ARIAS-SMITH-1998]. Each angle follows from
            its sine and cosine, so small and large ones are accurate.

        """
        turn, cosines, away = self._aligned(x, y)
        shares = []
        for c, column in zip(cosines, _transpose(away), strict=True):
            sine = math.hypot(*column)
            if c <= 1e-12:
                raise ValueError(
                    "a direction of one space is orthogonal to the other one; there is "
                    "more than one shortest way"
                )
            shares.append(math.atan2(sine, c) / sine if sine > 0.0 else 1.0)
        return _flatten(
            tuple(
                tuple(
                    math.fsum(w * s * u for w, s, u in zip(row, shares, t, strict=True))
                    for t in turn
                )
                for row in away
            )
        )

    @_equation("EQ-OPT-GRASS-002")
    def _aligned(
        self, x: Sequence[float], y: Sequence[float]
    ) -> tuple[Matrix, tuple[float, ...], Matrix]:
        """Return the rotation and cosines of the angles, and the rest of the columns.

        References:
            [EQ-OPT-GRASS-002]. ``X'Y = P C Q'`` and ``Y Q - X P C``.

        """
        xm, ym = self.as_matrix(x), self.as_matrix(y)
        parts = singular_value_decomposition(matmul(_transpose(xm), ym))
        turned = matmul(ym, parts.v)
        # Twice, because the first difference loses digits for small angles.
        away = _outside(xm, _outside(xm, turned))
        return parts.u, tuple(min(c, 1.0) for c in parts.singular_values), away

    @_equation("EQ-OPT-GRASS-002")
    def principal_angles(
        self, x: Sequence[float], y: Sequence[float]
    ) -> tuple[float, ...]:
        """Return the angles between two spaces, the smallest one first.

        References:
            [EQ-OPT-GRASS-002]. From the sines below 45 degrees and from the cosines
            above.

        """
        _, cosines, away = self._aligned(x, y)
        sines = sorted(singular_value_decomposition(away).singular_values[: self._p])
        return tuple(
            math.asin(min(s, 1.0)) if s * s < 0.5 else math.acos(c)
            for s, c in zip(sines, sorted(cosines, reverse=True), strict=True)
        )

    @_equation("EQ-OPT-GRASS-002")
    def distance(self, x: Sequence[float], y: Sequence[float]) -> float:
        """Return the length of the shortest way between two spaces.

        References:
            [EQ-OPT-GRASS-002]. The root of the sum of the squared angles.

        """
        return math.hypot(*self.principal_angles(x, y))

    @_equation("EQ-OPT-GRASS-001")
    @_source("REF-EDELMAN-ARIAS-SMITH-1998", where=None, relation="background")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Carry a tangent vector along the shortest way to another space.

        The result belongs to the matrix ``y`` that was given, also if another matrix
        would describe the same space.

        References:
            [EQ-OPT-GRASS-001], [REF-EDELMAN-ARIAS-SMITH-1998]. Parallel transport: the
            part along the way turns with it, the rest stays.

        """
        xm, ym = self.as_matrix(x), self.as_matrix(y)
        turn, cosines, away = self._aligned(x, y)
        vm = _to_matrix(_checked(v, self._ambient, "v"), self._n, self._p)
        moved = [list(row) for row in vm]
        for k, column in enumerate(_transpose(away)):
            sine = math.hypot(*column)
            if sine <= 1e-300:
                continue
            u = [a / sine for a in column]
            first = [
                math.fsum(a * t[k] for a, t in zip(row, turn, strict=True))
                for row in xm
            ]
            share = [
                math.fsum(a * row[j] for a, row in zip(u, vm, strict=True))
                for j in range(self._p)
            ]
            size = math.hypot(sine, cosines[k])
            for row, a, b in zip(moved, u, first, strict=True):
                change = a * (cosines[k] / size - 1.0) - b * sine / size
                for j, s in enumerate(share):
                    row[j] += change * s
        # From the basis at the end of the way to the given one.
        end = self.exponential(x, self.logarithm(x, y))
        basis = matmul(_transpose(self.as_matrix(end)), ym)
        return self.project_tangent(
            y, _flatten(matmul(tuple(map(tuple, moved)), basis))
        )

    @_equation("EQ-OPT-GRASS-001")
    @_source("REF-EDELMAN-ARIAS-SMITH-1998", where=None, relation="background")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return the second derivative along ``V`` of a function of the space.

        References:
            [EQ-OPT-GRASS-001], [REF-EDELMAN-ARIAS-SMITH-1998].
            ``(1 - X X') H[V] - V X'G``.

        """
        n, p = self._n, self._p
        xm = self.as_matrix(x)
        vm = _to_matrix(_checked(v, self._ambient, "v"), n, p)
        gm = _to_matrix(_checked(euclidean_gradient, self._ambient, "gradient"), n, p)
        hm = _to_matrix(
            _checked(euclidean_hessian_vector, self._ambient, "hessian"), n, p
        )
        bend = matmul(vm, matmul(_transpose(xm), gm))
        return self.project_tangent(
            x,
            _flatten(
                tuple(
                    tuple(a - b for a, b in zip(s, t, strict=True))
                    for s, t in zip(hm, bend, strict=True)
                )
            ),
        )

    @_equation("EQ-OPT-GRASS-003")
    def mean(
        self, points: Sequence[Sequence[float]], weights: Sequence[float] | None = None
    ) -> Vector:
        """Return the space with the smallest sum of squared distances.

        Args:
            points: Spaces that are not too far from each other; the result is unique if
                all of them lie within 45 degrees of one space.
            weights: Weights, equal by default.

        Raises:
            ValueError: If there are no points or the weights do not fit.
            ArithmeticError: If the iteration does not converge.

        References:
            [EQ-OPT-GRASS-003]. The mean of the logarithms is zero.

        """
        shares = [1.0] * len(points) if weights is None else [float(w) for w in weights]
        finite_entries(shares, "weights")
        total = math.fsum(shares)
        if (
            not points
            or len(shares) != len(points)
            or min(shares) < 0.0
            or total <= 0.0
        ):
            raise ValueError("one weight per point is needed, not all zero")
        center: Vector = self._point(points[0])
        for _ in range(200):
            steps = [self.logarithm(center, y) for y in points]
            step = tuple(
                math.fsum(w * s for w, s in zip(shares, entries, strict=True)) / total
                for entries in zip(*steps, strict=True)
            )
            center = self.exponential(center, step)
            if math.hypot(*step) <= 1e-13:
                return center
        raise ArithmeticError("the spaces are too far from each other for a mean")


@_equation("EQ-OPT-GRASS-001")
def _outside(x: Matrix, z: Matrix) -> Matrix:
    """Return ``Z - X X'Z``.

    References:
        [EQ-OPT-GRASS-001]. The part outside of the space.

    """
    inside = matmul(x, matmul(_transpose(x), z))
    return tuple(
        tuple(a - b for a, b in zip(s, t, strict=True))
        for s, t in zip(z, inside, strict=True)
    )
