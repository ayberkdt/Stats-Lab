"""Embedded manifolds with an explicit metric, projection and retraction.

A manifold here is a smooth submanifold of a Euclidean space of flat vectors
(``tuple[float, ...]``) with the metric inherited from that space. Points and
tangent vectors are both stored as flat ambient vectors (matrices row by row),
so the same optimizer code serves every manifold and product manifolds are
concatenations of blocks.

Implemented: :class:`EuclideanSpace`, :class:`Sphere`, :class:`Stiefel` (QR
retraction with a positive ``R`` diagonal), :class:`SpecialOrthogonal3`
(Rodrigues exponential) and :class:`ProductManifold` (sum metric);
:class:`PolarStiefel` is the Stiefel manifold with the polar retraction. The
protocols :class:`Manifold`, :class:`TransportManifold` and
:class:`HessianManifold` state what a new manifold must provide.

Every ``retract`` is a retraction (``R_x(0) = x`` and ``DR_x(0)`` the
identity). It is the exponential map of the induced metric only for the
Euclidean space and for SO(3); the sphere and Stiefel retractions are not
exponential maps; the polar retraction of :meth:`Stiefel.polar_retract` is a
retraction too, not the exponential map. :func:`check_retraction` measures
both properties numerically.

Assumptions:
    Points are exactly on the manifold up to the tolerance of the manifold;
    ``check_point`` and ``check_tangent`` report the residual and raise when it
    exceeds the tolerance. ``project_tangent`` and ``retract`` assume a valid
    point and do not re-check it.

Common pitfalls:
    - The Stiefel metric is the embedded Euclidean one, not the canonical
      metric, and objectives invariant under ``X -> X Q`` have non-unique
      minimizers: compare the projectors ``X X'``, not the columns.
    - The Riemannian Hessian is not the projected Euclidean Hessian; the
      curvature term of ``riemannian_hvp`` is required.
    - On SO(3) the norm of ``R Omega`` in the Frobenius metric is
      ``sqrt(2) t`` with ``t = ||(W_32, W_13, W_21)||``, which is the rotation
      angle only for ``t <= pi``.
    - Roundoff leaves a point off the manifold by about machine epsilon per
      step; ``check_point`` returns that drift.

References:
    [EQ-OPT-RIEM-001], [EQ-OPT-RIEM-002], [EQ-OPT-RIEM-003],
    [EQ-OPT-RIEM-004], [EQ-OPT-RIEM-007], [EQ-OPT-RIEM-011].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.core._dense import symmetric_part as _symmetric_part
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_vector,
    dot,
    householder_qr,
    matmul,
    symmetric_eigen,
)

_DEFAULT_TOLERANCE = 1e-9
_METRIC_TOLERANCE = 1e-8


@runtime_checkable
class Manifold(Protocol):
    """What the Riemannian optimizers need from a manifold.

    Points and tangent vectors are flat ambient vectors. ``check_point`` and
    ``check_tangent`` return a residual and raise ``ValueError`` when it
    exceeds the tolerance (``tolerance=math.inf`` never raises).

    References:
        [EQ-OPT-RIEM-001], [EQ-OPT-RIEM-004]. No equation is evaluated.

    """

    @property
    @_equation("EQ-OPT-RIEM-004")
    def name(self) -> str:
        """Return a short label of the manifold.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @property
    @_equation("EQ-OPT-RIEM-004")
    def ambient_size(self) -> int:
        """Return the length of a flat point.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @property
    @_equation("EQ-OPT-RIEM-004")
    def dimension(self) -> int:
        """Return the dimension of the manifold.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-OPT-RIEM-004")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return the constraint residual of ``x``; raise if too large.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-OPT-RIEM-004")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return the tangency residual of ``v`` at ``x``; raise if too large.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-OPT-RIEM-004")
    def inner(
        self, x: Sequence[float], u: Sequence[float], v: Sequence[float]
    ) -> float:
        """Return the metric ``<u, v>_x``.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-OPT-RIEM-004")
    def norm(self, x: Sequence[float], v: Sequence[float]) -> float:
        """Return ``sqrt(<v, v>_x)``.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-OPT-RIEM-004")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return the metric projection of an ambient vector onto ``T_x M``.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...

    @_equation("EQ-OPT-RIEM-004")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the retraction ``R_x(v)``.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        ...


@runtime_checkable
class TransportManifold(Manifold, Protocol):
    """A manifold that also provides a vector transport.

    References:
        [EQ-OPT-RIEM-006]. No equation is evaluated.

    """

    @_equation("EQ-OPT-RIEM-006")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Return a vector transport of ``v`` from ``T_x M`` to ``T_y M``.

        References:
            [EQ-OPT-RIEM-006]. No mathematical equation is evaluated.

        """
        ...


@runtime_checkable
class HessianManifold(Manifold, Protocol):
    """A manifold that also provides the Riemannian Hessian action.

    References:
        [EQ-OPT-RIEM-008]. No equation is evaluated.

    """

    @_equation("EQ-OPT-RIEM-008")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return ``Hess f(x)[v]`` from the ambient gradient and Hessian action.

        References:
            [EQ-OPT-RIEM-008]. No mathematical equation is evaluated.

        """
        ...


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _checked(values: Sequence[float], size: int, name: str) -> Vector:
    """Validate a flat vector of the expected length.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    vector = as_vector(values, name=name)
    if len(vector) != size:
        raise ValueError(f"{name} must have length {size}, got {len(vector)}")
    return vector


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _tolerance(value: float | None, default: float) -> float:
    """Resolve an optional tolerance, allowing ``inf`` (never raise).

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("tolerance must be a real number")
    if math.isnan(value) or value < 0.0:
        raise ValueError("tolerance must be nonnegative")
    return float(value)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _raise_if_over(label: str, residual: float, limit: float) -> float:
    """Raise ``ValueError`` when ``residual`` exceeds ``limit``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if not residual <= limit:
        raise ValueError(
            f"{label}: residual {residual:.3e} exceeds tolerance {limit:.3e}"
        )
    return residual


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _to_matrix(flat: Sequence[float], rows: int, columns: int) -> Matrix:
    """Reshape a flat row-major vector into a matrix.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    return tuple(tuple(flat[i * columns : (i + 1) * columns]) for i in range(rows))


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _flatten(matrix: Matrix) -> Vector:
    """Flatten a matrix row by row.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    return tuple(value for row in matrix for value in row)


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _transpose(matrix: Matrix) -> Matrix:
    """Return the transpose of a nonempty matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No mathematical equation is
        evaluated.

    """
    return tuple(zip(*matrix, strict=True))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 2.3", relation="background")
def _frobenius(matrix: Matrix) -> float:
    """Return the Frobenius norm of a matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.3]. No named equation is needed.

    """
    return math.hypot(*(value for row in matrix for value in row))


@_equation("EQ-OPT-RIEM-002")
def _orthogonal_projection(x: Vector, z: Vector, rows: int, columns: int) -> Vector:
    """Return ``Z - X sym(X' Z)`` for the flat matrices ``X`` and ``Z``.

    References:
        [EQ-OPT-RIEM-002]. Derived here.

    """
    xm = _to_matrix(x, rows, columns)
    zm = _to_matrix(z, rows, columns)
    sym = _symmetric_part(matmul(_transpose(xm), zm))
    correction = matmul(xm, sym)
    return tuple(zv - cv for zv, cv in zip(z, _flatten(correction), strict=True))


@_equation("EQ-OPT-RIEM-008")
def _orthogonal_hvp(
    x: Vector,
    v: Vector,
    egrad: Vector,
    ehvp: Vector,
    rows: int,
    columns: int,
) -> Vector:
    """Return ``Pi_X(ehvp - V sym(X' egrad))`` for flat matrices.

    References:
        [EQ-OPT-RIEM-008]. Derived here.

    """
    xm = _to_matrix(x, rows, columns)
    vm = _to_matrix(v, rows, columns)
    gm = _to_matrix(egrad, rows, columns)
    sym = _symmetric_part(matmul(_transpose(xm), gm))
    curvature = _flatten(matmul(vm, sym))
    combined = tuple(h - c for h, c in zip(ehvp, curvature, strict=True))
    return _orthogonal_projection(x, combined, rows, columns)


class _EmbeddedBase:
    """Shared behaviour of manifolds with the ambient Euclidean metric.

    References:
        [EQ-OPT-RIEM-004]. No equation is evaluated.

    """

    _name: str
    _ambient: int
    _dimension: int
    _tolerance: float

    @property
    @_equation("EQ-OPT-RIEM-004")
    def name(self) -> str:
        """Return a short label of the manifold.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return self._name

    @property
    @_equation("EQ-OPT-RIEM-004")
    def ambient_size(self) -> int:
        """Return the length of a flat point.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return self._ambient

    @property
    @_equation("EQ-OPT-RIEM-004")
    def dimension(self) -> int:
        """Return the dimension of the manifold.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return self._dimension

    @property
    @_equation("EQ-OPT-RIEM-004")
    def tolerance(self) -> float:
        """Return the default geometric tolerance of the checks.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return self._tolerance

    @_equation("EQ-OPT-RIEM-004")
    def inner(
        self, x: Sequence[float], u: Sequence[float], v: Sequence[float]
    ) -> float:
        """Return the embedded Euclidean (Frobenius) metric ``<u, v>``.

        Args:
            x: Base point (unused: the metric is the same at every point).
            u: Ambient vector.
            v: Ambient vector.

        Returns:
            ``sum_i u_i v_i``.

        References:
            [EQ-OPT-RIEM-004].

        """
        del x
        return dot(_checked(u, self._ambient, "u"), _checked(v, self._ambient, "v"))

    @_equation("EQ-OPT-RIEM-004")
    def norm(self, x: Sequence[float], v: Sequence[float]) -> float:
        """Return the norm of ``v`` in the embedded Euclidean metric.

        Args:
            x: Base point (unused).
            v: Ambient vector.

        Returns:
            ``sqrt(<v, v>)``.

        References:
            [EQ-OPT-RIEM-004].

        """
        del x
        return math.hypot(*_checked(v, self._ambient, "v"))

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _point(self, x: Sequence[float]) -> Vector:
        """Validate a flat point.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
            evaluated.

        """
        return _checked(x, self._ambient, "x")


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive_int(value: object, name: str, minimum: int) -> int:
    """Validate an integer at least ``minimum``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


class EuclideanSpace(_EmbeddedBase):
    """The flat space ``R^n`` with the Euclidean metric.

    Args:
        size: Dimension ``n >= 1``.
        tolerance: Default tolerance of the checks (unused residuals are 0).

    Attributes:
        name: ``"euclidean"``.

    References:
        [EQ-OPT-RIEM-004].

    """

    @_equation("EQ-OPT-RIEM-004")
    def __init__(self, size: int, *, tolerance: float = _DEFAULT_TOLERANCE) -> None:
        """Create the space.

        Args:
            size: Dimension ``n >= 1``.
            tolerance: Default tolerance of the checks.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        n = _positive_int(size, "size", 1)
        self._name = "euclidean"
        self._ambient = n
        self._dimension = n
        self._tolerance = _tolerance(tolerance, _DEFAULT_TOLERANCE)

    @_equation("EQ-OPT-RIEM-004")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Validate a point (finite, right length); the residual is zero.

        Args:
            x: Candidate point.
            tolerance: Unused; accepted for the protocol.

        Returns:
            ``0.0``.

        References:
            [EQ-OPT-RIEM-004].

        """
        self._point(x)
        _tolerance(tolerance, self._tolerance)
        return 0.0

    @_equation("EQ-OPT-RIEM-004")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Validate a tangent vector (finite, right length); residual zero.

        Args:
            x: Base point.
            v: Candidate tangent vector.
            tolerance: Unused; accepted for the protocol.

        Returns:
            ``0.0``.

        References:
            [EQ-OPT-RIEM-004].

        """
        self._point(x)
        _checked(v, self._ambient, "v")
        _tolerance(tolerance, self._tolerance)
        return 0.0

    @_equation("EQ-OPT-RIEM-004")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return ``z`` (every vector is tangent).

        Args:
            x: Base point.
            z: Ambient vector.

        Returns:
            The validated vector.

        References:
            [EQ-OPT-RIEM-004].

        """
        self._point(x)
        return _checked(z, self._ambient, "z")

    @_equation("EQ-OPT-RIEM-004")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return ``x + v``, the exponential map of the flat metric.

        Args:
            x: Point.
            v: Tangent vector.

        Returns:
            ``x + v``.

        References:
            [EQ-OPT-RIEM-004].

        """
        xv, vv = self._point(x), _checked(v, self._ambient, "v")
        return tuple(a + b for a, b in zip(xv, vv, strict=True))

    @_equation("EQ-OPT-RIEM-006")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Return ``v`` (parallel transport in a flat space is the identity).

        Args:
            x: Source point.
            y: Target point.
            v: Tangent vector.

        Returns:
            The validated vector.

        References:
            [EQ-OPT-RIEM-006].

        """
        self._point(x)
        self._point(y)
        return _checked(v, self._ambient, "v")

    @_equation("EQ-OPT-RIEM-008")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return the Euclidean Hessian action (no curvature term).

        Args:
            x: Point.
            v: Tangent vector.
            euclidean_gradient: Ambient gradient (unused).
            euclidean_hessian_vector: ``Hess f(x) v``.

        Returns:
            The validated Hessian action.

        References:
            [EQ-OPT-RIEM-008].

        """
        self._point(x)
        _checked(v, self._ambient, "v")
        _checked(euclidean_gradient, self._ambient, "euclidean_gradient")
        return _checked(
            euclidean_hessian_vector, self._ambient, "euclidean_hessian_vector"
        )


class Sphere(_EmbeddedBase):
    """The unit sphere ``S^{n-1}`` in ``R^n`` with the induced metric.

    Args:
        size: Ambient dimension ``n >= 2``.
        tolerance: Default tolerance of the checks.

    Attributes:
        name: ``"sphere"``.

    References:
        [EQ-OPT-RIEM-001].

    """

    @_equation("EQ-OPT-RIEM-001")
    def __init__(self, size: int, *, tolerance: float = _DEFAULT_TOLERANCE) -> None:
        """Create the sphere.

        Args:
            size: Ambient dimension ``n >= 2``.
            tolerance: Default tolerance of the checks.

        References:
            [EQ-OPT-RIEM-001]. No mathematical equation is evaluated.

        """
        n = _positive_int(size, "size", 2)
        self._name = "sphere"
        self._ambient = n
        self._dimension = n - 1
        self._tolerance = _tolerance(tolerance, _DEFAULT_TOLERANCE)

    @_equation("EQ-OPT-RIEM-001")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return ``|||x|| - 1|``; raise if it exceeds the tolerance.

        Args:
            x: Candidate point.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The norm residual.

        Raises:
            ValueError: If the length is wrong or the residual is too large.

        References:
            [EQ-OPT-RIEM-001].

        """
        residual = abs(math.hypot(*self._point(x)) - 1.0)
        return _raise_if_over(
            "point is not on the sphere",
            residual,
            _tolerance(tolerance, self._tolerance),
        )

    @_equation("EQ-OPT-RIEM-001")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return ``|x'v| / (1 + ||v||)``; raise if it exceeds the tolerance.

        Args:
            x: Base point (checked too).
            v: Candidate tangent vector.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The relative tangency residual.

        Raises:
            ValueError: If a point or vector is invalid or the residual is
                too large.

        References:
            [EQ-OPT-RIEM-001].

        """
        limit = _tolerance(tolerance, self._tolerance)
        xv = self._point(x)
        self.check_point(xv, tolerance=limit)
        vv = _checked(v, self._ambient, "v")
        residual = abs(dot(xv, vv)) / (1.0 + math.hypot(*vv))
        return _raise_if_over("vector is not tangent to the sphere", residual, limit)

    @_equation("EQ-OPT-RIEM-001")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return ``z - x (x'z)`` for a unit ``x``.

        Args:
            x: Point on the sphere.
            z: Ambient vector.

        Returns:
            The orthogonal projection onto ``T_x S``.

        References:
            [EQ-OPT-RIEM-001].

        """
        xv, zv = self._point(x), _checked(z, self._ambient, "z")
        c = dot(xv, zv)
        return tuple(zi - c * xi for xi, zi in zip(xv, zv, strict=True))

    @_equation("EQ-OPT-RIEM-001")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the normalization retraction ``(x + v) / ||x + v||``.

        This is a retraction, not the exponential map of the sphere.

        Args:
            x: Point on the sphere.
            v: Tangent vector at ``x``.

        Returns:
            The normalized point.

        Raises:
            ValueError: If ``x + v`` is zero or not finite.

        References:
            [EQ-OPT-RIEM-001].

        """
        xv, vv = self._point(x), _checked(v, self._ambient, "v")
        s = tuple(a + b for a, b in zip(xv, vv, strict=True))
        length = math.hypot(*s)
        if not (length > 0.0 and math.isfinite(length)):
            raise ValueError("retraction failed: x + v is zero or not finite")
        return tuple(value / length for value in s)

    @_equation("EQ-OPT-RIEM-006")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Return the projection transport ``Pi_y v``.

        This is a vector transport by projection, not parallel transport.

        Args:
            x: Source point.
            y: Target point.
            v: Tangent vector at ``x``.

        Returns:
            ``v - y (y'v)``.

        References:
            [EQ-OPT-RIEM-006].

        """
        self._point(x)
        return self.project_tangent(y, v)

    @_equation("EQ-OPT-RIEM-008")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return ``Pi_x(H v) - (x'g) v``.

        Args:
            x: Point on the sphere.
            v: Tangent vector at ``x``.
            euclidean_gradient: Ambient gradient ``g = grad f(x)``.
            euclidean_hessian_vector: Ambient Hessian action ``H v``.

        Returns:
            The Riemannian Hessian action of the embedded metric.

        References:
            [EQ-OPT-RIEM-008].

        """
        xv = self._point(x)
        vv = _checked(v, self._ambient, "v")
        gv = _checked(euclidean_gradient, self._ambient, "euclidean_gradient")
        hv = self.project_tangent(
            xv,
            _checked(
                euclidean_hessian_vector, self._ambient, "euclidean_hessian_vector"
            ),
        )
        c = dot(xv, gv)
        return tuple(h - c * vi for h, vi in zip(hv, vv, strict=True))


class Stiefel(_EmbeddedBase):
    """The Stiefel manifold ``St(n, p) = {X : X'X = I_p}`` of ``n x p`` matrices.

    Matrices are stored row by row. The metric is the embedded Euclidean
    (Frobenius) one, not the canonical metric.

    Args:
        rows: ``n >= 1``.
        columns: ``p`` with ``1 <= p <= n``.
        tolerance: Default tolerance of the checks.

    Attributes:
        name: ``"stiefel"``.

    References:
        [EQ-OPT-RIEM-002].

    """

    @_equation("EQ-OPT-RIEM-002")
    def __init__(
        self, rows: int, columns: int, *, tolerance: float = _DEFAULT_TOLERANCE
    ) -> None:
        """Create the manifold.

        Args:
            rows: ``n >= 1``.
            columns: ``p`` with ``1 <= p <= n``.
            tolerance: Default tolerance of the checks.

        References:
            [EQ-OPT-RIEM-002]. No mathematical equation is evaluated.

        """
        n = _positive_int(rows, "rows", 1)
        p = _positive_int(columns, "columns", 1)
        if p > n:
            raise ValueError("columns must not exceed rows")
        self._n = n
        self._p = p
        self._name = "stiefel"
        self._ambient = n * p
        self._dimension = n * p - p * (p + 1) // 2
        self._tolerance = _tolerance(tolerance, _DEFAULT_TOLERANCE)

    @property
    @_equation("EQ-OPT-RIEM-002")
    def shape(self) -> tuple[int, int]:
        """Return ``(n, p)``.

        References:
            [EQ-OPT-RIEM-002]. No mathematical equation is evaluated.

        """
        return (self._n, self._p)

    @_equation("EQ-OPT-RIEM-002")
    def as_matrix(self, x: Sequence[float]) -> Matrix:
        """Return the ``n x p`` matrix of a flat point or vector.

        Args:
            x: Flat vector of length ``n p``.

        Returns:
            The matrix, row by row.

        References:
            [EQ-OPT-RIEM-002]. No mathematical equation is evaluated.

        """
        return _to_matrix(self._point(x), self._n, self._p)

    @_equation("EQ-OPT-RIEM-002")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return ``||X'X - I||_F``; raise if it exceeds the tolerance.

        Args:
            x: Candidate point.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The orthogonality residual.

        Raises:
            ValueError: If the length is wrong or the residual is too large.

        References:
            [EQ-OPT-RIEM-002].

        """
        xm = _to_matrix(self._point(x), self._n, self._p)
        gram = matmul(_transpose(xm), xm)
        residual = _frobenius(
            tuple(
                tuple(g - (1.0 if i == j else 0.0) for j, g in enumerate(row))
                for i, row in enumerate(gram)
            )
        )
        return _raise_if_over(
            "point is not on the Stiefel manifold",
            residual,
            _tolerance(tolerance, self._tolerance),
        )

    @_equation("EQ-OPT-RIEM-002")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return ``||X'V + V'X||_F / (1 + ||V||_F)``; raise if too large.

        Args:
            x: Base point (checked too).
            v: Candidate tangent vector.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The relative tangency residual.

        Raises:
            ValueError: If a point or vector is invalid or the residual is
                too large.

        References:
            [EQ-OPT-RIEM-002].

        """
        limit = _tolerance(tolerance, self._tolerance)
        xv = self._point(x)
        self.check_point(xv, tolerance=limit)
        vv = _checked(v, self._ambient, "v")
        xm = _to_matrix(xv, self._n, self._p)
        vm = _to_matrix(vv, self._n, self._p)
        cross = matmul(_transpose(xm), vm)
        residual = _frobenius(
            tuple(
                tuple(cross[i][j] + cross[j][i] for j in range(self._p))
                for i in range(self._p)
            )
        ) / (1.0 + math.hypot(*vv))
        return _raise_if_over(
            "vector is not tangent to the Stiefel manifold", residual, limit
        )

    @_equation("EQ-OPT-RIEM-002")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return ``Z - X sym(X'Z)``.

        Args:
            x: Point on the manifold.
            z: Ambient matrix, flat.

        Returns:
            The orthogonal projection onto ``T_X St`` in the embedded metric.

        References:
            [EQ-OPT-RIEM-002].

        """
        return _orthogonal_projection(
            self._point(x), _checked(z, self._ambient, "z"), self._n, self._p
        )

    @_equation("EQ-OPT-RIEM-002")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 5.2", relation="background")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the Q factor of ``X + V`` with a positive ``R`` diagonal.

        This is the QR retraction, not the exponential map.

        Args:
            x: Point on the manifold.
            v: Tangent vector at ``x``.

        Returns:
            The thin Q factor with the sign fixed so that ``R_jj > 0``.

        Raises:
            ValueError: If ``X + V`` is rank deficient (the factor is not
                determined).

        References:
            [EQ-OPT-RIEM-002], [REF-GOLUB-VANLOAN-2013, Section 5.2].

        """
        xv, vv = self._point(x), _checked(v, self._ambient, "v")
        shifted = _to_matrix(
            tuple(a + b for a, b in zip(xv, vv, strict=True)), self._n, self._p
        )
        factor = householder_qr(shifted)
        if not factor.full_rank:
            raise ValueError(
                "retraction failed: X + V is rank deficient in columns "
                f"{list(factor.rank_deficient)}"
            )
        signs = tuple(-1.0 if factor.r[j][j] < 0.0 else 1.0 for j in range(self._p))
        return _flatten(
            tuple(
                tuple(value * s for value, s in zip(row, signs, strict=True))
                for row in factor.q
            )
        )

    @_equation("EQ-OPT-RIEM-011")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 8.5", relation="background")
    @_scientific_method(
        "uncertis.stiefel.polar_retract", operation="numerics.manifold.retraction"
    )
    def polar_retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the orthogonal polar factor of ``X + V``.

        For ``A = X + V`` of full column rank the polar decomposition is
        ``A = Z P`` with ``Z'Z = I_p`` and ``P = (A'A)^(1/2)`` symmetric
        positive definite; ``Z = A (A'A)^(-1/2)`` is the matrix with
        orthonormal columns closest to ``A`` in the Frobenius norm. It is
        computed here from the eigendecomposition of the ``p x p`` matrix
        ``A'A`` (for a tangent ``V``, ``A'A = I + V'V``, whose eigenvalues
        are at least one). This is a retraction, not the exponential map, and
        it differs from the QR retraction of :meth:`retract` for ``p > 1``.

        Accuracy: forming ``A'A`` squares the condition number, so before
        the correction below the orthogonality error is about
        ``eps lambda_max/lambda_min`` of ``A'A``; for a tangent ``V`` that is
        ``eps (1 + s_max^2)/(1 + s_min^2)`` with ``s`` the singular values of
        ``V``, a few ``eps`` for a step of length one but about ``2e-9`` at
        ``||V|| = 1e4``. Up to three Newton-Schulz steps
        ``Z <- Z (3 I - Z'Z)/2`` (quadratic convergence of the orthogonality
        error) are therefore applied while ``||Z'Z - I||_F`` exceeds
        ``4 p eps``; if the residual is still above the tolerance of the
        manifold the point is refused, so a returned point always passes
        :meth:`check_point`.

        Args:
            x: Point on the manifold.
            v: Tangent vector at ``x``.

        Returns:
            The orthogonal polar factor, flat.

        Raises:
            ValueError: If ``A'A`` has a smallest eigenvalue at or below
                ``1e-13`` times the largest (``X + V`` is numerically rank
                deficient and the factor is not determined), or if the
                orthogonality residual after the correction exceeds the
                tolerance of the manifold.

        References:
            [EQ-OPT-RIEM-011], [REF-GOLUB-VANLOAN-2013, Section 8.5] (the
            symmetric eigendecomposition used).

        """
        xv, vv = self._point(x), _checked(v, self._ambient, "v")
        shifted = _to_matrix(
            tuple(a + b for a, b in zip(xv, vv, strict=True)), self._n, self._p
        )
        gram = matmul(_transpose(shifted), shifted)
        gram = _symmetric_part(gram)
        values, vectors = symmetric_eigen(gram)
        if not values[0] > 1e-13 * values[-1]:
            raise ValueError(
                "polar retraction failed: X + V is rank deficient "
                f"(smallest eigenvalue of (X+V)'(X+V) is {values[0]:.3e}, "
                f"largest {values[-1]:.3e})"
            )
        scaled = tuple(
            tuple(vectors[i][k] / math.sqrt(values[k]) for k in range(self._p))
            for i in range(self._p)
        )
        inverse_root = matmul(scaled, _transpose(vectors))
        z = matmul(shifted, inverse_root)
        identity = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(self._p))
            for i in range(self._p)
        )
        for _ in range(3):
            g = matmul(_transpose(z), z)
            residual = _frobenius(
                tuple(
                    tuple(g[i][j] - identity[i][j] for j in range(self._p))
                    for i in range(self._p)
                )
            )
            if residual <= 4.0 * self._p * 2.0**-52:
                break
            correction = tuple(
                tuple(1.5 * identity[i][j] - 0.5 * g[i][j] for j in range(self._p))
                for i in range(self._p)
            )
            z = matmul(z, correction)
        flat = _flatten(z)
        self.check_point(flat)
        return flat

    @_equation("EQ-OPT-RIEM-006")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Return the projection transport ``Pi_Y V``.

        Args:
            x: Source point.
            y: Target point.
            v: Tangent vector at ``x``.

        Returns:
            ``V - Y sym(Y'V)``.

        References:
            [EQ-OPT-RIEM-006].

        """
        self._point(x)
        return self.project_tangent(y, v)

    @_equation("EQ-OPT-RIEM-008")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return ``Pi_X(H V - V sym(X'G))`` of the embedded metric.

        Args:
            x: Point on the manifold.
            v: Tangent vector at ``x``.
            euclidean_gradient: Ambient gradient ``G``, flat.
            euclidean_hessian_vector: Ambient Hessian action ``H V``, flat.

        Returns:
            The Riemannian Hessian action.

        References:
            [EQ-OPT-RIEM-008].

        """
        return _orthogonal_hvp(
            self._point(x),
            _checked(v, self._ambient, "v"),
            _checked(euclidean_gradient, self._ambient, "euclidean_gradient"),
            _checked(
                euclidean_hessian_vector, self._ambient, "euclidean_hessian_vector"
            ),
            self._n,
            self._p,
        )


class PolarStiefel(Stiefel):
    """The Stiefel manifold with the polar retraction as ``retract``.

    Identical to :class:`Stiefel` (same metric, projection, projection
    transport and Hessian action) except that :meth:`retract` is
    :meth:`Stiefel.polar_retract`, so every optimizer that takes a manifold
    can use it. The retraction is a retraction, not the exponential map.

    Attributes:
        name: ``"stiefel_polar"``.

    References:
        [EQ-OPT-RIEM-011].

    """

    @_equation("EQ-OPT-RIEM-011")
    def __init__(
        self, rows: int, columns: int, *, tolerance: float = _DEFAULT_TOLERANCE
    ) -> None:
        """Create the manifold.

        Args:
            rows: ``n >= 1``.
            columns: ``p`` with ``1 <= p <= n``.
            tolerance: Default tolerance of the checks.

        References:
            [EQ-OPT-RIEM-011]. No mathematical equation is evaluated.

        """
        super().__init__(rows, columns, tolerance=tolerance)
        self._name = "stiefel_polar"

    @_equation("EQ-OPT-RIEM-011")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the polar retraction (see :meth:`Stiefel.polar_retract`).

        Args:
            x: Point on the manifold.
            v: Tangent vector at ``x``.

        Returns:
            The orthogonal polar factor of ``X + V``.

        Raises:
            ValueError: If ``X + V`` is numerically rank deficient.

        References:
            [EQ-OPT-RIEM-011].

        """
        return self.polar_retract(x, v)


@_equation("EQ-OPT-RIEM-003")
def _sinc(theta: float) -> float:
    """Return ``sin(theta) / theta`` with the limit 1 at zero.

    References:
        [EQ-OPT-RIEM-003]. Derived here.

    """
    return 1.0 if theta == 0.0 else math.sin(theta) / theta


@_equation("EQ-OPT-RIEM-003")
def _half_angle_cosine_gap(theta: float) -> float:
    """Return ``(1 - cos theta) / theta^2`` as ``sinc(theta/2)^2 / 2``.

    The half-angle form has no cancellation for small ``theta``.

    References:
        [EQ-OPT-RIEM-003]. Derived here.

    """
    return 0.5 * _sinc(0.5 * theta) ** 2


class SpecialOrthogonal3(_EmbeddedBase):
    """The rotation group ``SO(3)`` as ``3 x 3`` matrices stored row by row.

    The metric is the Frobenius one, ``<R W1, R W2> = tr(W1' W2)``, which is
    bi-invariant, so ``retract`` (``R expm(W)``, Rodrigues) is the exponential
    map of this metric. The norm of ``R W`` is ``sqrt(2) t`` with
    ``t = ||(W_32, W_13, W_21)||``; ``t`` is the rotation angle of ``expm(W)``
    only for ``t <= pi`` (the angle is ``|((t + pi) mod 2 pi) - pi|``).

    Args:
        tolerance: Default tolerance of the checks.

    Attributes:
        name: ``"so3"``.

    References:
        [EQ-OPT-RIEM-003].

    """

    @_equation("EQ-OPT-RIEM-003")
    def __init__(self, *, tolerance: float = _DEFAULT_TOLERANCE) -> None:
        """Create the manifold.

        Args:
            tolerance: Default tolerance of the checks.

        References:
            [EQ-OPT-RIEM-003]. No mathematical equation is evaluated.

        """
        self._name = "so3"
        self._ambient = 9
        self._dimension = 3
        self._tolerance = _tolerance(tolerance, _DEFAULT_TOLERANCE)

    @_equation("EQ-OPT-RIEM-003")
    def as_matrix(self, x: Sequence[float]) -> Matrix:
        """Return the ``3 x 3`` matrix of a flat point or vector.

        Args:
            x: Flat vector of length 9.

        Returns:
            The matrix, row by row.

        References:
            [EQ-OPT-RIEM-003]. No mathematical equation is evaluated.

        """
        return _to_matrix(self._point(x), 3, 3)

    @_equation("EQ-OPT-RIEM-003")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return ``max(||R'R - I||_F, |det R - 1|)``; raise if too large.

        Args:
            x: Candidate point.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The orthogonality and orientation residual.

        Raises:
            ValueError: If the length is wrong or the residual is too large.
                A reflection has ``det = -1`` and gives residual 2.

        References:
            [EQ-OPT-RIEM-003].

        """
        r = _to_matrix(self._point(x), 3, 3)
        gram = matmul(_transpose(r), r)
        orth = _frobenius(
            tuple(
                tuple(g - (1.0 if i == j else 0.0) for j, g in enumerate(row))
                for i, row in enumerate(gram)
            )
        )
        det = (
            r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
        )
        residual = max(orth, abs(det - 1.0))
        return _raise_if_over(
            "point is not in SO(3)", residual, _tolerance(tolerance, self._tolerance)
        )

    @_equation("EQ-OPT-RIEM-003")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return ``||R'V + V'R||_F / (1 + ||V||_F)``; raise if too large.

        Args:
            x: Base point (checked too).
            v: Candidate tangent vector.
            tolerance: Overrides the default; ``math.inf`` never raises.

        Returns:
            The relative tangency residual (``R'V`` must be skew).

        Raises:
            ValueError: If a point or vector is invalid or the residual is
                too large.

        References:
            [EQ-OPT-RIEM-003].

        """
        limit = _tolerance(tolerance, self._tolerance)
        xv = self._point(x)
        self.check_point(xv, tolerance=limit)
        vv = _checked(v, 9, "v")
        cross = matmul(_transpose(_to_matrix(xv, 3, 3)), _to_matrix(vv, 3, 3))
        residual = _frobenius(
            tuple(tuple(cross[i][j] + cross[j][i] for j in range(3)) for i in range(3))
        ) / (1.0 + math.hypot(*vv))
        return _raise_if_over("vector is not tangent to SO(3)", residual, limit)

    @_equation("EQ-OPT-RIEM-003")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Return ``R skew(R'Z) = Z - R sym(R'Z)``.

        Args:
            x: Rotation matrix, flat.
            z: Ambient matrix, flat.

        Returns:
            The orthogonal projection onto ``T_R SO(3)``.

        References:
            [EQ-OPT-RIEM-003].

        """
        return _orthogonal_projection(self._point(x), _checked(z, 9, "z"), 3, 3)

    @_equation("EQ-OPT-RIEM-003")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return ``R expm(W)`` with ``W = skew(R'V)`` by Rodrigues' formula.

        ``expm(W) = I + sinc(t) W + (1 - cos t)/t^2 W^2`` with
        ``t = ||(W_32, W_13, W_21)||`` (the rotation angle for ``t <= pi``);
        both coefficients are evaluated without cancellation, so the result
        is orthogonal to rounding at ``t`` near 0, ``pi`` and beyond. For
        tangent ``V`` this is the exponential map of the Frobenius metric.

        Args:
            x: Rotation matrix, flat.
            v: Tangent vector at ``x``, flat.

        Returns:
            The rotated matrix, flat.

        References:
            [EQ-OPT-RIEM-003].

        """
        rm = _to_matrix(self._point(x), 3, 3)
        vm = _to_matrix(_checked(v, 9, "v"), 3, 3)
        cross = matmul(_transpose(rm), vm)
        w = tuple(
            tuple(0.5 * (cross[i][j] - cross[j][i]) for j in range(3)) for i in range(3)
        )
        theta = math.hypot(w[2][1], w[0][2], w[1][0])
        a = _sinc(theta)
        b = _half_angle_cosine_gap(theta)
        w2 = matmul(w, w)
        rodrigues = tuple(
            tuple(
                (1.0 if i == j else 0.0) + a * w[i][j] + b * w2[i][j] for j in range(3)
            )
            for i in range(3)
        )
        return _flatten(matmul(rm, rodrigues))

    @_equation("EQ-OPT-RIEM-006")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Return the projection transport ``Pi_Y V``.

        Args:
            x: Source rotation.
            y: Target rotation.
            v: Tangent vector at ``x``.

        Returns:
            ``V - Y sym(Y'V)``.

        References:
            [EQ-OPT-RIEM-006].

        """
        self._point(x)
        return self.project_tangent(y, v)

    @_equation("EQ-OPT-RIEM-008")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Return ``Pi_R(H V - V sym(R'G))`` of the Frobenius metric.

        Args:
            x: Rotation matrix, flat.
            v: Tangent vector at ``x``.
            euclidean_gradient: Ambient gradient ``G``, flat.
            euclidean_hessian_vector: Ambient Hessian action ``H V``, flat.

        Returns:
            The Riemannian Hessian action.

        References:
            [EQ-OPT-RIEM-008].

        """
        return _orthogonal_hvp(
            self._point(x),
            _checked(v, 9, "v"),
            _checked(euclidean_gradient, 9, "euclidean_gradient"),
            _checked(euclidean_hessian_vector, 9, "euclidean_hessian_vector"),
            3,
            3,
        )


@_equation("EQ-OPT-RIEM-008")
def _tangent_basis(manifold: Manifold, x: Vector) -> list[Vector]:
    """Return an orthonormal basis of ``T_x M`` by Gram-Schmidt on projections.

    A manifold that provides ``tangent_basis(x)`` (the SPD manifold: its metric
    scales with the point, so an absolute Gram-Schmidt threshold is wrong
    there) supplies the basis itself.

    References:
        [EQ-OPT-RIEM-008]. Derived here.

    """
    provided = getattr(manifold, "tangent_basis", None)
    if callable(provided):
        return [tuple(b) for b in provided(x)]
    basis: list[Vector] = []
    size = manifold.ambient_size
    for i in range(size):
        unit = tuple(1.0 if k == i else 0.0 for k in range(size))
        w = manifold.project_tangent(x, unit)
        for _ in range(2):
            for b in basis:
                w = tuple(
                    p - manifold.inner(x, b, w) * q for p, q in zip(w, b, strict=True)
                )
        length = manifold.norm(x, w)
        if length > 1e-8:
            basis.append(tuple(c / length for c in w))
        if len(basis) == manifold.dimension:
            break
    if len(basis) != manifold.dimension:
        raise ValueError(
            f"found {len(basis)} tangent directions, expected {manifold.dimension}"
        )
    return basis


class ProductManifold:
    """The product of manifolds with the sum metric and block retractions.

    A flat point is the concatenation of the component points in order. The
    metric is ``<u, v>_x = sum_k <u_k, v_k>_{x_k}`` with the metric of each
    component, so a component such as
    :class:`~uncertis.numerics.optimize.manifold.spd.SymmetricPositiveDefinite`
    keeps its affine-invariant metric inside the product. The ambient gradient
    is mapped block by block (``riemannian_gradient``: the component's own map
    if it has one, ``project_tangent`` otherwise), the Steihaug-CG frame is the
    concatenation of the block frames, and the retraction, the Hessian action
    and the tangent basis act per block.

    Args:
        components: One or more manifolds (objects satisfying :class:`Manifold`).
        tolerance: Default tolerance of the product checks, passed to each
            component check; ``None`` uses each component's own default.

    Attributes:
        name: ``"product(...)"`` with the component names.

    References:
        [EQ-OPT-RIEM-004].

    """

    @_equation("EQ-OPT-RIEM-004")
    def __init__(self, *components: Manifold, tolerance: float | None = None) -> None:
        """Create the product.

        Args:
            *components: One or more manifolds.
            tolerance: Optional shared tolerance.

        Raises:
            ValueError: If no component is given.
            TypeError: If a component does not satisfy :class:`Manifold`.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        if not components:
            raise ValueError("a product manifold needs at least one component")
        for index, component in enumerate(components):
            if not isinstance(component, Manifold):
                raise TypeError(f"component {index} does not satisfy Manifold")
        self._components = tuple(components)
        self._tolerance = (
            None if tolerance is None else _tolerance(tolerance, _DEFAULT_TOLERANCE)
        )
        offsets = [0]
        for component in self._components:
            offsets.append(offsets[-1] + component.ambient_size)
        self._offsets = tuple(offsets)

    @property
    @_equation("EQ-OPT-RIEM-004")
    def components(self) -> tuple[Manifold, ...]:
        """Return the component manifolds.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return self._components

    @property
    @_equation("EQ-OPT-RIEM-004")
    def name(self) -> str:
        """Return ``"product(a, b, ...)"``.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return "product(" + ", ".join(c.name for c in self._components) + ")"

    @property
    @_equation("EQ-OPT-RIEM-004")
    def ambient_size(self) -> int:
        """Return the total flat length.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return self._offsets[-1]

    @property
    @_equation("EQ-OPT-RIEM-004")
    def dimension(self) -> int:
        """Return the sum of the component dimensions.

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        return sum(c.dimension for c in self._components)

    @_equation("EQ-OPT-RIEM-004")
    def split(self, flat: Sequence[float], name: str = "x") -> tuple[Vector, ...]:
        """Cut a flat vector into the component blocks.

        Args:
            flat: Flat vector of length ``ambient_size``.
            name: Name used in error messages.

        Returns:
            One tuple per component.

        Raises:
            ValueError: If the length does not match (a dimension mismatch).

        References:
            [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

        """
        vector = _checked(flat, self.ambient_size, name)
        return tuple(
            vector[self._offsets[i] : self._offsets[i + 1]]
            for i in range(len(self._components))
        )

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def _limit(self, tolerance: float | None) -> float | None:
        """Resolve the tolerance passed to each component.

        References:
            Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
            evaluated.

        """
        return self._tolerance if tolerance is None else _tolerance(tolerance, 0.0)

    @_equation("EQ-OPT-RIEM-004")
    def check_point(
        self, x: Sequence[float], *, tolerance: float | None = None
    ) -> float:
        """Return the largest component residual; raise if one is too large.

        Args:
            x: Candidate flat point.
            tolerance: Overrides every component default.

        Returns:
            The maximum residual over the blocks.

        References:
            [EQ-OPT-RIEM-004].

        """
        limit = self._limit(tolerance)
        return max(
            c.check_point(block, tolerance=limit)
            for c, block in zip(self._components, self.split(x), strict=True)
        )

    @_equation("EQ-OPT-RIEM-004")
    def check_tangent(
        self,
        x: Sequence[float],
        v: Sequence[float],
        *,
        tolerance: float | None = None,
    ) -> float:
        """Return the largest component tangency residual.

        Args:
            x: Base point.
            v: Candidate tangent vector.
            tolerance: Overrides every component default.

        Returns:
            The maximum residual over the blocks.

        References:
            [EQ-OPT-RIEM-004].

        """
        limit = self._limit(tolerance)
        return max(
            c.check_tangent(xb, vb, tolerance=limit)
            for c, xb, vb in zip(
                self._components, self.split(x), self.split(v, "v"), strict=True
            )
        )

    @_equation("EQ-OPT-RIEM-004")
    def inner(
        self, x: Sequence[float], u: Sequence[float], v: Sequence[float]
    ) -> float:
        """Return the sum of the block metrics.

        Args:
            x: Base point.
            u: Tangent vector.
            v: Tangent vector.

        Returns:
            ``sum_k <u_k, v_k>_{x_k}``.

        References:
            [EQ-OPT-RIEM-004].

        """
        return math.fsum(
            c.inner(xb, ub, vb)
            for c, xb, ub, vb in zip(
                self._components,
                self.split(x),
                self.split(u, "u"),
                self.split(v, "v"),
                strict=True,
            )
        )

    @_equation("EQ-OPT-RIEM-004")
    def norm(self, x: Sequence[float], v: Sequence[float]) -> float:
        """Return the norm of the sum metric.

        Args:
            x: Base point.
            v: Tangent vector.

        Returns:
            ``sqrt(sum_k ||v_k||^2)``.

        References:
            [EQ-OPT-RIEM-004].

        """
        return math.hypot(
            *(
                c.norm(xb, vb)
                for c, xb, vb in zip(
                    self._components, self.split(x), self.split(v, "v"), strict=True
                )
            )
        )

    @_equation("EQ-OPT-RIEM-004")
    def project_tangent(self, x: Sequence[float], z: Sequence[float]) -> Vector:
        """Project block by block.

        Args:
            x: Base point.
            z: Ambient vector.

        Returns:
            The concatenated block projections.

        References:
            [EQ-OPT-RIEM-004].

        """
        return tuple(
            value
            for c, xb, zb in zip(
                self._components, self.split(x), self.split(z, "z"), strict=True
            )
            for value in c.project_tangent(xb, zb)
        )

    @_equation("EQ-OPT-RIEM-004")
    def retract(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Retract block by block.

        Args:
            x: Point.
            v: Tangent vector.

        Returns:
            The concatenated block retractions.

        References:
            [EQ-OPT-RIEM-004].

        """
        return tuple(
            value
            for c, xb, vb in zip(
                self._components, self.split(x), self.split(v, "v"), strict=True
            )
            for value in c.retract(xb, vb)
        )

    @_equation("EQ-OPT-RIEM-004")
    @_equation("EQ-OPT-RIEM-009")
    def riemannian_gradient(
        self, x: Sequence[float], euclidean_gradient: Sequence[float]
    ) -> Vector:
        """Map an ambient gradient to the Riemannian gradient block by block.

        A component with a ``riemannian_gradient`` (the SPD manifold, for which
        it is ``P sym(G) P``) uses it; any other component uses its
        ``project_tangent``, which is the gradient map of an embedded metric.

        Args:
            x: Point.
            euclidean_gradient: Ambient gradient of the objective.

        Returns:
            The concatenated block gradients, the tangent vector ``g`` with
            ``<g, v>_x = <grad f, v>`` for every tangent ``v``.

        References:
            [EQ-OPT-RIEM-004], [EQ-OPT-RIEM-009].

        """
        out: list[float] = []
        for c, xb, gb in zip(
            self._components,
            self.split(x),
            self.split(euclidean_gradient, "euclidean_gradient"),
            strict=True,
        ):
            mapper = getattr(c, "riemannian_gradient", None)
            if callable(mapper):
                out.extend(mapper(xb, gb))
                continue
            if hasattr(c, "to_orthonormal_frame"):
                # A framed component without its own gradient map may have a
                # metric other than the dot product, for which project_tangent
                # would be the wrong gradient: refuse it.
                self._require_dot_metric(c, xb, gb)
            out.extend(c.project_tangent(xb, gb))
        return tuple(out)

    @staticmethod
    @_equation("EQ-OPT-RIEM-010")
    def _require_dot_metric(
        component: Manifold, xb: Sequence[float], vb: Sequence[float]
    ) -> None:
        """Raise if a component metric differs from the dot product on ``vb``.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        plain = math.fsum(a * a for a in vb)
        if abs(component.inner(xb, vb, vb) - plain) > _METRIC_TOLERANCE * (1.0 + plain):
            raise ValueError(
                f"the metric of component {component.name} is not the ambient dot "
                "product and the component has no "
                "riemannian_gradient / to_orthonormal_frame/from_orthonormal_frame"
            )

    @_equation("EQ-OPT-RIEM-010")
    def _frame(
        self, x: Sequence[float], v: Sequence[float], name: str, forward: bool
    ) -> Vector:
        """Apply the block frame map (or its inverse) to a flat vector.

        A component without frame maps must have the ambient dot product as
        its metric at its block of ``x``; otherwise the identity would not be
        an isometry and the call raises.

        References:
            [EQ-OPT-RIEM-010]. No mathematical equation is evaluated.

        """
        out: list[float] = []
        for c, xb, vb in zip(
            self._components, self.split(x), self.split(v, name), strict=True
        ):
            to_frame = getattr(c, "to_orthonormal_frame", None)
            from_frame = getattr(c, "from_orthonormal_frame", None)
            if callable(to_frame) and callable(from_frame):
                out.extend((to_frame if forward else from_frame)(xb, vb))
                continue
            self._require_dot_metric(c, xb, vb)
            out.extend(vb)
        return tuple(out)

    @_equation("EQ-OPT-RIEM-004")
    @_equation("EQ-OPT-RIEM-010")
    def to_orthonormal_frame(self, x: Sequence[float], v: Sequence[float]) -> Vector:
        """Return the block frame coordinates of a tangent vector.

        The map is an isometry from the tangent space with the sum metric to
        flat vectors with the Euclidean norm: each block is mapped by its
        component's frame, or kept as it is for an ambient-metric component.

        Args:
            x: Base point.
            v: Tangent vector.

        Returns:
            The concatenated block frames (length ``ambient_size``).

        Raises:
            ValueError: If a component without frame maps has a metric that
                differs from the dot product at this point.

        References:
            [EQ-OPT-RIEM-004], [EQ-OPT-RIEM-010].

        """
        return self._frame(x, v, "v", True)

    @_equation("EQ-OPT-RIEM-004")
    @_equation("EQ-OPT-RIEM-010")
    def from_orthonormal_frame(self, x: Sequence[float], w: Sequence[float]) -> Vector:
        """Return the tangent vector whose block frames are ``w`` (the inverse).

        Args:
            x: Base point.
            w: Concatenated block frames.

        Returns:
            The tangent vector.

        Raises:
            ValueError: As for :meth:`to_orthonormal_frame`.

        References:
            [EQ-OPT-RIEM-004], [EQ-OPT-RIEM-010].

        """
        return self._frame(x, w, "w", False)

    @_equation("EQ-OPT-RIEM-004")
    @_equation("EQ-OPT-RIEM-008")
    def tangent_basis(self, x: Sequence[float]) -> list[Vector]:
        """Return a basis of the tangent space, orthonormal in the sum metric.

        Each component supplies its own basis (``tangent_basis`` if it has one,
        Gram-Schmidt on projections otherwise); a basis vector of component
        ``k`` is padded with zeros in the other blocks, so vectors of different
        blocks are orthogonal in the sum metric.

        Args:
            x: Base point.

        Returns:
            ``dimension`` flat tangent vectors.

        References:
            [EQ-OPT-RIEM-004], [EQ-OPT-RIEM-008].

        """
        basis: list[Vector] = []
        blocks = self.split(x)
        for index, (c, xb) in enumerate(zip(self._components, blocks, strict=True)):
            before = (0.0,) * self._offsets[index]
            after = (0.0,) * (self._offsets[-1] - self._offsets[index + 1])
            for b in _tangent_basis(c, xb):
                basis.append(before + tuple(b) + after)
        return basis

    @_equation("EQ-OPT-RIEM-006")
    def transport(
        self, x: Sequence[float], y: Sequence[float], v: Sequence[float]
    ) -> Vector:
        """Transport block by block.

        Args:
            x: Source point.
            y: Target point.
            v: Tangent vector at ``x``.

        Returns:
            The concatenated block transports.

        Raises:
            NotImplementedError: If a component has no ``transport``.

        References:
            [EQ-OPT-RIEM-006].

        """
        out: list[float] = []
        for c, xb, yb, vb in zip(
            self._components,
            self.split(x),
            self.split(y, "y"),
            self.split(v, "v"),
            strict=True,
        ):
            if not isinstance(c, TransportManifold):
                raise NotImplementedError(f"component {c.name} has no transport")
            out.extend(c.transport(xb, yb, vb))
        return tuple(out)

    @_equation("EQ-OPT-RIEM-008")
    def riemannian_hvp(
        self,
        x: Sequence[float],
        v: Sequence[float],
        euclidean_gradient: Sequence[float],
        euclidean_hessian_vector: Sequence[float],
    ) -> Vector:
        """Apply the block Hessian formulas.

        The Hessian of the product is block diagonal in the curvature terms;
        the coupling between blocks lives in the ambient Hessian action.

        Args:
            x: Point.
            v: Tangent vector.
            euclidean_gradient: Ambient gradient.
            euclidean_hessian_vector: Ambient Hessian action.

        Returns:
            The concatenated block actions.

        Raises:
            NotImplementedError: If a component has no ``riemannian_hvp``.

        References:
            [EQ-OPT-RIEM-008].

        """
        out: list[float] = []
        for c, xb, vb, gb, hb in zip(
            self._components,
            self.split(x),
            self.split(v, "v"),
            self.split(euclidean_gradient, "euclidean_gradient"),
            self.split(euclidean_hessian_vector, "euclidean_hessian_vector"),
            strict=True,
        ):
            if not isinstance(c, HessianManifold):
                raise NotImplementedError(f"component {c.name} has no riemannian_hvp")
            out.extend(c.riemannian_hvp(xb, vb, gb, hb))
        return tuple(out)

    @_equation("EQ-OPT-RIEM-008")
    def hessian_available(self) -> bool:
        """Return whether every component provides ``riemannian_hvp``.

        Returns:
            ``True`` when all components satisfy :class:`HessianManifold`.

        References:
            [EQ-OPT-RIEM-008]. No mathematical equation is evaluated.

        """
        return all(isinstance(c, HessianManifold) for c in self._components)

    @_equation("EQ-OPT-RIEM-006")
    def transport_available(self) -> bool:
        """Return whether every component provides a transport.

        Returns:
            ``True`` when all components satisfy :class:`TransportManifold`.

        References:
            [EQ-OPT-RIEM-006]. No mathematical equation is evaluated.

        """
        return all(isinstance(c, TransportManifold) for c in self._components)


@dataclass(frozen=True, slots=True)
class RetractionCheck:
    """Numerical test of the two defining properties of a retraction.

    The scan runs along the unit tangent direction ``u = v / ||v||`` (both
    properties are homogeneous in ``v``), so a tiny ``v`` cannot hide an error.

    Attributes:
        identity_error: ``||R_x(0) - x||``.
        max_point_residual: Largest ``check_point`` residual of the retracted
            points at the scanned steps.
        errors: ``(t, ||R_x(t u) - (x + t u)||)`` for ``t = 2^-j``.
        slope: Slope of ``log2(error)`` against ``log2(t)`` over the entries
            above ``1e-14`` (about 2 for a retraction, about 1 when
            ``DR_x(0)`` is not the identity); ``nan`` if fewer than two
            entries qualify.
        conclusive: ``False`` when exactly one entry is above ``1e-14`` (no
            slope, and the errors are not all negligible).
        consistent: ``True`` only when the check is conclusive, the identity
            error and the point residual are within ``tolerance`` and either the
            slope is at least ``1.5`` or every error is at most ``1e-6 t``.

    References:
        [EQ-OPT-RIEM-007].

    """

    identity_error: float
    max_point_residual: float
    errors: tuple[tuple[float, float], ...]
    slope: float
    conclusive: bool
    consistent: bool


@_equation("EQ-OPT-RIEM-007")
@_scientific_method(
    "uncertis.check_retraction", operation="numerics.optimize.retraction_check"
)
def check_retraction(
    manifold: Manifold,
    x: Sequence[float],
    v: Sequence[float],
    *,
    exponents: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    tolerance: float = 1e-9,
) -> RetractionCheck:
    """Test ``R_x(0) = x``, ``R_x(t u)`` on the manifold and ``DR_x(0) = id``.

    The first-order property is read from the scan ``t = 2^-j`` along the unit
    direction ``u = v / ||v||``: a retraction has
    ``||R_x(t u) - x - t u|| = O(t^2)``, whereas ``DR_x(0) != id`` gives an
    error of order ``t``.

    Args:
        manifold: Manifold under test.
        x: Point on the manifold.
        v: Nonzero tangent vector at ``x``.
        exponents: The ``j`` of the scan ``t = 2^-j`` (at least two).
        tolerance: Threshold for the identity error and the point residual.

    Returns:
        The :class:`RetractionCheck` record.

    Raises:
        ValueError: If ``x`` is not a point, ``v`` is not tangent or is zero,
            or fewer than two exponents are given.

    References:
        [EQ-OPT-RIEM-007].

    """
    known_number(tolerance, "tolerance")
    for exponent in exponents:
        integer_at_least(exponent, "exponents", 0)
    xv = tuple(x)
    manifold.check_point(xv)
    manifold.check_tangent(xv, v)
    vv = tuple(v)
    js = tuple(exponents)
    if len(js) < 2:
        raise ValueError("exponents needs at least two entries")
    length = manifold.norm(xv, vv)
    if not length > 0.0:
        raise ValueError("v must be nonzero")
    uv = tuple(c / length for c in vv)
    zero = tuple(0.0 for _ in vv)
    start = manifold.retract(xv, zero)
    identity_error = math.hypot(*(a - b for a, b in zip(start, xv, strict=True)))
    worst = manifold.check_point(start, tolerance=math.inf)
    errors: list[tuple[float, float]] = []
    for j in js:
        t = 2.0**-j
        moved = manifold.retract(xv, tuple(t * c for c in uv))
        worst = max(worst, manifold.check_point(moved, tolerance=math.inf))
        gap = math.hypot(
            *(m - (a + t * c) for m, a, c in zip(moved, xv, uv, strict=True))
        )
        errors.append((t, gap))
    usable = [(math.log2(t), math.log2(e)) for t, e in errors if e > 1e-14]
    slope = math.nan
    if len(usable) >= 2:
        mean_t = math.fsum(u for u, _ in usable) / len(usable)
        mean_e = math.fsum(e for _, e in usable) / len(usable)
        spread = math.fsum((u - mean_t) ** 2 for u, _ in usable)
        if spread > 0.0:
            slope = math.fsum((u - mean_t) * (e - mean_e) for u, e in usable) / spread
    conclusive = len(usable) != 1 and not (len(usable) >= 2 and math.isnan(slope))
    if not usable:
        first_order = all(e <= 1e-6 * t for t, e in errors)
    else:
        first_order = not math.isnan(slope) and slope >= 1.5
    consistent = (
        conclusive
        and first_order
        and identity_error <= tolerance
        and worst <= tolerance
    )
    return RetractionCheck(
        identity_error=identity_error,
        max_point_residual=worst,
        errors=tuple(errors),
        slope=slope,
        conclusive=conclusive,
        consistent=bool(consistent),
    )


@_equation("EQ-OPT-RIEM-004")
def require_manifold(manifold: object) -> Manifold:
    """Return ``manifold`` if it satisfies the :class:`Manifold` protocol.

    Args:
        manifold: Candidate object.

    Returns:
        The same object, typed as :class:`Manifold`.

    Raises:
        TypeError: If a required attribute is missing.

    References:
        [EQ-OPT-RIEM-004]. No mathematical equation is evaluated.

    """
    if not isinstance(manifold, Manifold):
        raise TypeError("manifold does not satisfy the Manifold protocol")
    return manifold
