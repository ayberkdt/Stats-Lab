"""Matrices with a fixed rank as a manifold.

The matrices of the size ``m x n`` with the rank ``r`` form a smooth surface of the
dimension ``(m + n - r) r`` in the space of all matrices ([EQ-TEN-MAN-003]). Low-rank
approximations with weights or with missing entries are minimizations on it. The class
provides what the Riemannian optimizers need, second derivatives included.

Main entry points:
    ``FixedRankMatrices``: the manifold for the optimizers of this package.

Assumptions:
    A point has exactly the given rank. Its smallest singular value is the distance to
    the matrices with a smaller rank and the radius of curvature of the surface.

Common pitfalls:
    - The surface is not closed. A minimization can run towards a smaller rank; the
      check of the point then fails.
    - Points are complete matrices. For large tables use
      :func:`~uncertis.numerics.tensor.minimize_on_trains`.

References:
    [EQ-TEN-MAN-003], [EQ-OPT-RIEM-008], [REF-VANDEREYCKEN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import Vector, singular_value_decomposition
from uncertis.numerics.optimize.manifold.embedded import (
    _DEFAULT_TOLERANCE,
    _checked,
    _EmbeddedBase,
    _positive_int,
    _raise_if_over,
    _to_matrix,
    _tolerance,
)

__all__ = ["FixedRankMatrices"]

Rows = list[list[float]]


class FixedRankMatrices(_EmbeddedBase):
    """The matrices of a given size and rank with the scalar product of the entries.

    Points and tangent vectors are flat, row by row.

    References:
        [EQ-TEN-MAN-003], [REF-VANDEREYCKEN-2013].

    """

    @_equation("EQ-TEN-MAN-003")
    def __init__(
        self,
        rows: int,
        columns: int,
        rank: int,
        *,
        tolerance: float = _DEFAULT_TOLERANCE,
    ) -> None:
        """Set the sizes.

        Args:
            rows: Number of rows.
            columns: Number of columns.
            rank: The rank, at most the smaller of both.
            tolerance: Default tolerance of the checks.

        Raises:
            TypeError: If a size is not an integer.
            ValueError: If a size is out of range.

        References:
            [EQ-TEN-MAN-003]. No equation is evaluated.

        """
        self._m = _positive_int(rows, "rows", 1)
        self._n = _positive_int(columns, "columns", 1)
        self._r = _positive_int(rank, "rank", 1)
        if self._r > min(self._m, self._n):
            raise ValueError("rank must not exceed the number of rows or columns")
        self._ambient = self._m * self._n
        self._dimension = (self._m + self._n - self._r) * self._r
        self._tolerance = _tolerance(tolerance, _DEFAULT_TOLERANCE)
        self._name = f"FixedRank({self._m}, {self._n}, {self._r})"
        self._known: tuple[Vector, Rows, list[float], Rows, float] | None = None

    @property
    @_equation("EQ-TEN-MAN-003")
    def shape(self) -> tuple[int, int]:
        """Return the numbers of rows and columns.

        References:
            [EQ-TEN-MAN-003]. No equation is evaluated.

        """
        return self._m, self._n

    @property
    @_equation("EQ-TEN-MAN-003")
    def rank(self) -> int:
        """Return the rank.

        References:
            [EQ-TEN-MAN-003]. No equation is evaluated.

        """
        return self._r

    @_equation("EQ-TEN-MAN-003")
    @_equation("EQ-LINALG-SVD-001")
    def _factors(self, x: Vector) -> tuple[Rows, list[float], Rows, float]:
        """Return ``U'``, the singular values, ``V'`` and the norm of the rest.

        References:
            [EQ-TEN-MAN-003], [EQ-LINALG-SVD-001]. The last result is kept, because
            the optimizers ask for the same point several times.

        """
        if self._known is None or self._known[0] != x:
            full = singular_value_decomposition(_to_matrix(x, self._m, self._n))
            keep = range(self._r)
            values = list(full.singular_values)
            self._known = (
                x,
                [[row[k] for row in full.u] for k in keep],
                values[: self._r],
                [[row[k] for row in full.v] for k in keep],
                math.hypot(*values[self._r :]),
            )
        return self._known[1:]

    @_equation("EQ-TEN-MAN-003")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return the distance to the rank relative to the norm.

        Args:
            x: Candidate point.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The norm of the singular values behind the rank divided by that of all.

        Raises:
            ValueError: If the length is wrong, the residual is too large, or the
                matrix has a smaller rank.

        References:
            [EQ-TEN-MAN-003].

        """
        point = self._point(x)
        limit = _tolerance(tolerance, self._tolerance)
        _, values, _, rest = self._factors(point)
        size = math.hypot(*values, rest)
        if limit < math.inf and values[-1] <= 1e-14 * values[0]:
            raise ValueError(f"the matrix has a smaller rank than {self._r}")
        return _raise_if_over(
            "the matrix has a larger rank", rest / size if size > 0.0 else 0.0, limit
        )

    @_equation("EQ-TEN-MAN-003")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return the part of ``v`` outside of the tangent space.

        Args:
            x: Base point (checked too).
            v: Candidate tangent vector.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            Its norm divided by one plus the norm of ``v``.

        Raises:
            ValueError: If a point or vector is invalid or the residual is too large.

        References:
            [EQ-TEN-MAN-003].

        """
        limit = _tolerance(tolerance, self._tolerance)
        self.check_point(x, tolerance=limit)
        vector = _checked(v, self._ambient, "v")
        inside = self.project_tangent(x, vector)
        rest = math.hypot(*(a - b for a, b in zip(vector, inside, strict=True)))
        return _raise_if_over(
            "the vector is not tangent to the matrices with this rank",
            rest / (1.0 + math.hypot(*vector)),
            limit,
        )

    @_equation("EQ-TEN-MAN-003")
    @_source("REF-VANDEREYCKEN-2013", where=None, relation="background")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return ``U U'Z + Z V V' - U U'Z V V'``.

        Args:
            x: Point on the manifold.
            z: Ambient matrix, flat.

        Returns:
            The orthogonal projection onto the tangent space.

        References:
            [EQ-TEN-MAN-003], [REF-VANDEREYCKEN-2013].

        """
        left, _, right, _ = self._factors(self._point(x))
        rows = self._rows(_checked(z, self._ambient, "z"))
        outside = _without(_without(rows, right, 1), left, 0)
        return tuple(
            a - b
            for row, rest in zip(rows, outside, strict=True)
            for a, b in zip(row, rest, strict=True)
        )

    @_equation("EQ-TEN-MAN-003")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the matrix of this rank that is closest to ``X + V``.

        Args:
            x: Point on the manifold.
            v: Tangent vector at ``x``.

        Returns:
            The leading part of the singular value decomposition.

        Raises:
            ValueError: If ``X + V`` has a smaller rank.

        References:
            [EQ-TEN-MAN-003]. A retraction of second order.

        """
        xv, vv = self._point(x), _checked(v, self._ambient, "v")
        moved = tuple(a + b for a, b in zip(xv, vv, strict=True))
        left, values, right, _ = self._factors(moved)
        if values[-1] <= 1e-14 * values[0]:
            raise ValueError("retraction failed: X + V has a smaller rank")
        return tuple(
            math.fsum(
                p[i] * s * q[j] for p, s, q in zip(left, values, right, strict=True)
            )
            for i in range(self._m)
            for j in range(self._n)
        )

    @_equation("EQ-TEN-MAN-003")
    @_equation("EQ-OPT-RIEM-006")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Return the projection of ``v`` onto the tangent space at ``y``.

        Args:
            x: Point at which ``v`` is tangent (its length is checked).
            y: Target point.
            v: Tangent vector at ``x``.

        Returns:
            The vector transport by projection.

        References:
            [EQ-TEN-MAN-003], [EQ-OPT-RIEM-006].

        """
        self._point(x)
        return self.project_tangent(y, v)

    @_equation("EQ-TEN-MAN-003")
    @_equation("EQ-OPT-RIEM-008")
    @_source("REF-VANDEREYCKEN-2013", where=None, relation="background")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return the Riemannian Hessian applied to a tangent vector.

        Args:
            x: Point on the manifold.
            v: Tangent vector.
            euclidean_gradient: Gradient ``G`` with respect to the entries.
            euclidean_hessian_vector: Product ``H`` of the second derivatives with
                respect to the entries and ``v``.

        Returns:
            ``P(H) + N W S^(-1) V' + U S^(-1) Z'N`` with the part ``N`` of ``G``
            outside of the tangent space and ``W = V_p``, ``Z = U_p`` of ``v``.

        References:
            [EQ-TEN-MAN-003], [EQ-OPT-RIEM-008], [REF-VANDEREYCKEN-2013]. The second
            term grows with the reciprocal of the smallest singular value.

        """
        left, values, right, _ = self._factors(self._point(x))
        slope = self._rows(_checked(euclidean_gradient, self._ambient, "gradient"))
        normal = _without(_without(slope, right, 1), left, 0)
        step = self._rows(_checked(v, self._ambient, "v"))
        flat = self.project_tangent(x, euclidean_hessian_vector)
        found = [list(row) for row in self._rows(flat)]
        for p, s, q in zip(left, values, right, strict=True):
            first = _times(normal, _times(step, p, 0), 1)
            second = _times(normal, _times(step, q, 1), 0)
            for i in range(self._m):
                for j in range(self._n):
                    found[i][j] += (first[i] * q[j] + p[i] * second[j]) / s
        return tuple(value for row in found for value in row)

    @_equation("EQ-TEN-MAN-003")
    def _rows(self, flat: Sequence[float]) -> Rows:
        """Return a flat matrix as a list of rows.

        References:
            [EQ-TEN-MAN-003]. No equation is evaluated.

        """
        n = self._n
        return [list(flat[i * n : (i + 1) * n]) for i in range(self._m)]


@_equation("EQ-TEN-MAN-003")
def _without(rows: Rows, basis: Rows, side: int) -> Rows:
    """Return a matrix without its part in the span of orthonormal vectors.

    Args:
        rows: The matrix.
        basis: The vectors.
        side: Zero if the vectors have the length of a column, one for a row.

    References:
        [EQ-TEN-MAN-003]. ``Z - U U'Z`` or ``Z - Z V V'``.

    """
    found = [list(row) for row in rows]
    for vector in basis:
        if side == 1:
            for row in found:
                part = math.fsum(a * b for a, b in zip(row, vector, strict=True))
                for j, value in enumerate(vector):
                    row[j] -= part * value
            continue
        for j in range(len(found[0])):
            part = math.fsum(a * row[j] for a, row in zip(vector, found, strict=True))
            for a, row in zip(vector, found, strict=True):
                row[j] -= part * a
    return found


@_equation("EQ-TEN-MAN-003")
def _times(rows: Rows, vector: Sequence[float], side: int) -> list[float]:
    """Return ``vector' rows`` for the side zero and ``rows vector`` for one.

    References:
        [EQ-TEN-MAN-003]. No equation of its own is evaluated.

    """
    lines = rows if side == 1 else zip(*rows, strict=True)
    return [
        math.fsum(a * b for a, b in zip(line, vector, strict=True)) for line in lines
    ]
