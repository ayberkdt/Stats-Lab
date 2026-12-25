"""Conformity risks of a bivariate measurand with elliptical or polygonal regions.

A true value ``q ~ N(mu, Sigma_q)`` in the plane is read as ``y = q + e`` with
``e ~ N(0, Sigma_e)`` independent of ``q``. The item conforms when ``q`` lies
in a tolerance region ``T`` and is accepted when ``y`` lies in an acceptance
region ``A``; each is a convex polygon or an ellipse. The rectangle is a
polygon, and for it every result equals the box results of
:mod:`uncertis.engineering.risk.lot.correlated` (derived here).

*Probability of a region.* For ``X ~ N(m, S)`` and a convex region ``R`` the
probability ``P(X in R)`` is a one-dimensional integral over the first
coordinate of the marginal density times the conditional probability of the
section of ``R`` at that abscissa, a difference of two normal distribution
functions [EQ-MEAS-CONF-050]. A polygon is cut at its vertex abscissae into
slabs in which both ends of the section are linear; an ellipse is
parametrised by ``x = c_x + a sin(theta)``, which turns the square-root ends
of its sections into smooth functions of ``theta``. Composite Gauss-Legendre
panels are used, as many as the standard deviations and the slopes require.

*Specific risks.* For a reading ``y`` the true value has the posterior
``N(m(y), S)`` with ``S = (Sigma_q^-1 + Sigma_e^-1)^-1`` (or ``Sigma_e`` for a
flat prior); the specific consumer's risk of accepting is ``1 - P(q in T | y)``
and the specific producer's risk of rejecting is ``P(q in T | y)``
[EQ-MEAS-CONF-051].

*Global risks.* ``P(accept)`` and ``P(conform)`` are region probabilities of
``y`` and ``q``; ``P(accept and conform)`` is the integral over ``A`` of the
density of ``y`` times the specific conformance probability, a nested rule
[EQ-MEAS-CONF-052].

*Guard band.* The acceptance region is the tolerance region shrunk by a factor
``s`` about a reference point; the largest ``s`` is found by bisection at which
the largest specific consumer's risk on the boundary of the shrunk region
equals the target [EQ-MEAS-CONF-053].

References:
    [EQ-MEAS-CONF-050], [EQ-MEAS-CONF-051], [EQ-MEAS-CONF-052],
    [EQ-MEAS-CONF-053], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least, known_number
from uncertis.engineering.risk.conformity.scalar import (
    _conformance_split,
    _legendre_rule,
)

__all__ = [
    "Ellipse",
    "ConvexPolygon",
    "GuardBandedRegion",
    "RegionGlobalRisks",
    "RegionSpecificRisk",
    "guard_banded_region",
    "region_global_risks",
    "region_probability",
    "region_specific_risk",
]

_STANDARD = NormalDist()
_CDF = _STANDARD.cdf
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_TRUNCATION = 8.0
_MAX_PANELS = 400
_WIDTH = 2.5
# Absolute resolution of a probability from the quadrature of ``_mass``: the
# omitted mass beyond eight standard deviations (below 1.3e-15) plus rounding.
_QUADRATURE_RESOLUTION = 2.0e-15
_EPS = 2.0**-52

Point = tuple[float, float]
Matrix = tuple[tuple[float, float], tuple[float, float]]
# (t0, t1, g, dx/dt bound, dy/dt bound); g(t) = (x, dx/dt, y_low, y_high)
_Piece = tuple[
    float, float, Callable[[float], tuple[float, float, float, float]], float, float
]


@cache
@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _rule(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the cached Gauss-Legendre rule of ``order`` nodes.

    Args:
        order: Number of nodes.

    Returns:
        Nodes and weights on ``[-1, 1]``.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    return _legendre_rule(order)


@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _composite(
    f: Callable[[float], float], a: float, b: float, order: int, panels: int
) -> float:
    """Integrate ``f`` over ``[a, b]`` by ``panels`` Gauss-Legendre panels.

    Args:
        f: Integrand.
        a: Lower end.
        b: Upper end.
        order: Nodes per panel.
        panels: Number of equal panels.

    Returns:
        The integral (zero when ``b <= a``).

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    if b <= a:
        return 0.0
    nodes, weights = _rule(order)
    h = (b - a) / panels
    half = 0.5 * h
    terms: list[float] = []
    for k in range(panels):
        mid = a + (k + 0.5) * h
        terms.extend(w * f(mid + half * x) for x, w in zip(nodes, weights, strict=True))
    return half * math.fsum(terms)


@_equation("EQ-MEAS-CONF-050")
def _pair(values: Sequence[float], name: str) -> Point:
    """Validate a pair of finite reals.

    Args:
        values: Two numbers.
        name: Name for messages.

    Returns:
        The pair as a tuple.

    Raises:
        ValueError: If the length is not two or a value is not finite.

    References:
        [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

    """
    if len(values) != 2:
        raise ValueError(f"{name} must have two components")
    a = require_finite_real(values[0], name=name)
    b = require_finite_real(values[1], name=name)
    return (float(a), float(b))


@_equation("EQ-MEAS-CONF-050")
def _matrix(rows: Sequence[Sequence[float]], name: str) -> Matrix:
    """Validate a symmetric positive definite two by two matrix.

    Args:
        rows: Two rows of two numbers.
        name: Name for messages.

    Returns:
        The matrix as nested tuples.

    Raises:
        ValueError: If it is not 2 by 2, not symmetric (relative 1e-12) or not
            positive definite.

    References:
        [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

    """
    if len(rows) != 2 or any(len(r) != 2 for r in rows):
        raise ValueError(f"{name} must be a 2 by 2 matrix")
    r0 = _pair(rows[0], name)
    r1 = _pair(rows[1], name)
    scale = max(abs(r0[0]), abs(r1[1]), abs(r0[1]), 1e-300)
    if abs(r0[1] - r1[0]) > 1e-12 * scale:
        raise ValueError(f"{name} must be symmetric")
    if r0[0] <= 0.0 or r1[1] <= 0.0 or r0[0] * r1[1] - r0[1] * r1[0] <= 0.0:
        raise ValueError(f"{name} must be positive definite")
    return ((r0[0], r0[1]), (r1[0], r1[1]))


@_equation("EQ-MEAS-CONF-051")
def _inverse(m: Matrix) -> Matrix:
    """Invert a two by two matrix.

    Args:
        m: A matrix with non-zero determinant.

    Returns:
        The inverse.

    References:
        [EQ-MEAS-CONF-051].

    """
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return (
        (m[1][1] / det, -m[0][1] / det),
        (-m[1][0] / det, m[0][0] / det),
    )


@_equation("EQ-MEAS-CONF-051")
def _mul(a: Matrix, b: Matrix) -> Matrix:
    """Multiply two two by two matrices.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        The product.

    References:
        [EQ-MEAS-CONF-051].

    """
    return tuple(  # type: ignore[return-value]
        tuple(a[i][0] * b[0][j] + a[i][1] * b[1][j] for j in range(2)) for i in range(2)
    )


# ------------------------------------------------------------------ regions


@dataclass(frozen=True)
class ConvexPolygon:
    """A convex polygon in the plane.

    Args:
        vertices: At least three vertices in order around the boundary,
            clockwise or counterclockwise (stored counterclockwise).

    Raises:
        ValueError: If a vertex is not a finite pair, the polygon has zero area,
            or the vertices do not turn in one direction.

    References:
        [EQ-MEAS-CONF-050].

    """

    vertices: tuple[Point, ...]

    @_equation("EQ-MEAS-CONF-050")
    def __post_init__(self) -> None:
        """Validate and orient the vertices.

        Raises:
            ValueError: If the polygon is degenerate or not convex.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        pts = tuple(_pair(v, "vertex") for v in self.vertices)
        if len(pts) < 3:
            raise ValueError("a polygon needs at least three vertices")
        n = len(pts)
        signs = set()
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            cx, cy = pts[(i + 2) % n]
            cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
            if cross != 0.0:
                signs.add(cross > 0.0)
        if len(signs) != 1:
            raise ValueError("the vertices must form a convex polygon")
        area2 = sum(
            pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
            for i in range(n)
        )
        if area2 == 0.0:
            raise ValueError("the polygon has zero area")
        object.__setattr__(self, "vertices", pts if area2 > 0.0 else pts[::-1])

    @classmethod
    @_equation("EQ-MEAS-CONF-050")
    def rectangle(
        cls, x_low: float, x_high: float, y_low: float, y_high: float
    ) -> ConvexPolygon:
        """Return the rectangle ``[x_low, x_high] x [y_low, y_high]``.

        Args:
            x_low: Left side.
            x_high: Right side, above ``x_low``.
            y_low: Bottom side.
            y_high: Top side, above ``y_low``.

        Returns:
            The rectangle as a polygon.

        Raises:
            ValueError: If a side is reversed.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        if not x_low < x_high or not y_low < y_high:
            raise ValueError("each lower side must be below its upper side")
        return cls(((x_low, y_low), (x_high, y_low), (x_high, y_high), (x_low, y_high)))

    @cached_property
    @_equation("EQ-MEAS-CONF-053")
    def area(self) -> float:
        """Return the area.

        Returns:
            The shoelace area.

        References:
            [EQ-MEAS-CONF-053].

        """
        v, n = self.vertices, len(self.vertices)
        return 0.5 * math.fsum(
            v[i][0] * v[(i + 1) % n][1] - v[(i + 1) % n][0] * v[i][1] for i in range(n)
        )

    @cached_property
    @_equation("EQ-MEAS-CONF-053")
    def centroid(self) -> Point:
        """Return the centroid of the area.

        Returns:
            The area centroid.

        References:
            [EQ-MEAS-CONF-053].

        """
        v, n = self.vertices, len(self.vertices)
        cross = [
            v[i][0] * v[(i + 1) % n][1] - v[(i + 1) % n][0] * v[i][1] for i in range(n)
        ]
        cx = math.fsum((v[i][0] + v[(i + 1) % n][0]) * cross[i] for i in range(n))
        cy = math.fsum((v[i][1] + v[(i + 1) % n][1]) * cross[i] for i in range(n))
        return (cx / (6.0 * self.area), cy / (6.0 * self.area))

    @cached_property
    @_equation("EQ-MEAS-CONF-050")
    def _slabs(self) -> tuple[tuple[float, float, float, float, float, float], ...]:
        """Return the slabs ``(x_a, x_b, y_low, slope_low, y_high, slope_high)``.

        Returns:
            One entry per interval between consecutive distinct vertex
            abscissae, with the lower and upper boundary line of the slab.

        References:
            [EQ-MEAS-CONF-050].

        """
        v, n = self.vertices, len(self.vertices)
        edges = []
        for i in range(n):
            (x1, y1), (x2, y2) = v[i], v[(i + 1) % n]
            if x1 == x2:
                continue
            if x1 > x2:
                x1, y1, x2, y2 = x2, y2, x1, y1
            edges.append((x1, y1, x2, y2))
        xs = sorted({p[0] for p in v})
        slabs = []
        for xa, xb in zip(xs[:-1], xs[1:], strict=True):
            mid = 0.5 * (xa + xb)
            lines = []
            for x1, y1, x2, y2 in edges:
                if x1 <= xa and x2 >= xb:
                    s = (y2 - y1) / (x2 - x1)
                    lines.append((y1 + s * (xa - x1), s, y1 + s * (mid - x1)))
            lines.sort(key=lambda t: t[2])
            lo, hi = lines[0], lines[-1]
            slabs.append((xa, xb, lo[0], lo[1], hi[0], hi[1]))
        return tuple(slabs)

    @_equation("EQ-MEAS-CONF-050")
    def x_range(self) -> tuple[float, float]:
        """Return the smallest and largest abscissa.

        Returns:
            ``(x_min, x_max)``.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        xs = [p[0] for p in self.vertices]
        return (min(xs), max(xs))

    @_equation("EQ-MEAS-CONF-050")
    def bounds(self) -> tuple[float, float, float, float]:
        """Return the bounding box ``(x_min, x_max, y_min, y_max)``.

        Returns:
            The extreme vertex coordinates.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        xs = [p[0] for p in self.vertices]
        ys = [p[1] for p in self.vertices]
        return (min(xs), max(xs), min(ys), max(ys))

    @_equation("EQ-MEAS-CONF-050")
    def pieces(self, lo: float, hi: float) -> list[_Piece]:
        """Return the smooth pieces of the section functions on ``[lo, hi]``.

        Args:
            lo: Left clip of the abscissa.
            hi: Right clip of the abscissa.

        Returns:
            One piece per slab meeting ``[lo, hi]``.

        References:
            [EQ-MEAS-CONF-050].

        """
        out: list[_Piece] = []
        for xa, xb, yl, sl, yh, sh in self._slabs:
            a, b = max(xa, lo), min(xb, hi)
            if b <= a:
                continue

            def g(
                t: float,
                xa: float = xa,
                yl: float = yl,
                sl: float = sl,
                yh: float = yh,
                sh: float = sh,
            ) -> tuple[float, float, float, float]:
                """Return the abscissa, its derivative and the section ends.

                References:
                    [EQ-MEAS-CONF-050].

                """
                return (t, 1.0, yl + sl * (t - xa), yh + sh * (t - xa))

            out.append((a, b, g, 1.0, max(abs(sl), abs(sh))))
        return out

    @_equation("EQ-MEAS-CONF-050")
    def contains(self, x: float, y: float) -> bool:
        """Return whether a point is in the closed polygon.

        Args:
            x: Abscissa.
            y: Ordinate.

        Returns:
            ``True`` if the point is inside or on the boundary.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        known_number(x, "x")
        known_number(y, "y")
        v, n = self.vertices, len(self.vertices)
        return all(
            (v[(i + 1) % n][0] - v[i][0]) * (y - v[i][1])
            - (v[(i + 1) % n][1] - v[i][1]) * (x - v[i][0])
            >= 0.0
            for i in range(n)
        )

    @_equation("EQ-MEAS-CONF-053")
    def boundary_point(self, u: float) -> Point:
        """Return the boundary point at fraction ``u`` of the perimeter.

        Args:
            u: Fraction in ``[0, 1)`` counterclockwise from the first vertex.

        Returns:
            The point.

        References:
            [EQ-MEAS-CONF-053].

        """
        v, n = self.vertices, len(self.vertices)
        lengths = [math.dist(v[i], v[(i + 1) % n]) for i in range(n)]
        s = (u % 1.0) * math.fsum(lengths)
        for i in range(n):
            if s <= lengths[i] or i == n - 1:
                f = min(s / lengths[i], 1.0)
                a, b = v[i], v[(i + 1) % n]
                return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            s -= lengths[i]
        return v[0]  # pragma: no cover

    @_equation("EQ-MEAS-CONF-053")
    def scaled(self, factor: float, about: Point | None = None) -> ConvexPolygon:
        """Return the polygon shrunk or stretched about a point.

        Args:
            factor: Positive factor.
            about: Fixed point; defaults to the area centroid.

        Returns:
            The image of every vertex under ``p -> about + factor (p - about)``.

        Raises:
            ValueError: If ``factor`` is not positive.

        References:
            [EQ-MEAS-CONF-053].

        """
        if not factor > 0.0:
            raise ValueError("factor must be positive")
        cx, cy = self.centroid if about is None else _pair(about, "about")
        return ConvexPolygon(
            tuple(
                (cx + factor * (x - cx), cy + factor * (y - cy))
                for x, y in self.vertices
            )
        )

    @_equation("EQ-MEAS-CONF-053")
    def reference_point(self) -> Point:
        """Return the default fixed point of a homothety, the centroid.

        Returns:
            The area centroid.

        References:
            [EQ-MEAS-CONF-053]. No mathematical equation is evaluated.

        """
        return self.centroid


@dataclass(frozen=True)
class Ellipse:
    """An ellipse with a centre, semi-axes and an orientation angle.

    The region is ``{c + a cos(p) u1 + b sin(p) u2}`` filled, with
    ``u1 = (cos t, sin t)`` and ``u2 = (-sin t, cos t)``.

    Args:
        center: Centre ``(c_x, c_y)``.
        semi_major: Semi-axis ``a`` along ``u1``.
        semi_minor: Semi-axis ``b`` along ``u2``.
        angle: Orientation ``t`` in radians.

    Raises:
        ValueError: If a semi-axis is not positive or a value is not finite.

    References:
        [EQ-MEAS-CONF-050].

    """

    center: Point
    semi_major: float
    semi_minor: float
    angle: float = 0.0

    @_equation("EQ-MEAS-CONF-050")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a semi-axis is not positive.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        object.__setattr__(self, "center", _pair(self.center, "center"))
        require_finite_real(self.semi_major, name="semi_major")
        require_finite_real(self.semi_minor, name="semi_minor")
        require_finite_real(self.angle, name="angle")
        if self.semi_major <= 0.0 or self.semi_minor <= 0.0:
            raise ValueError("the semi-axes must be positive")

    @cached_property
    @_equation("EQ-MEAS-CONF-050")
    def _shape(self) -> tuple[float, float, float]:
        """Return ``(b11, b12, b22)`` of ``(p - c)' B (p - c) <= 1``.

        Returns:
            The entries of the shape matrix ``B``.

        References:
            [EQ-MEAS-CONF-050].

        """
        c, s = math.cos(self.angle), math.sin(self.angle)
        p, q = 1.0 / self.semi_major**2, 1.0 / self.semi_minor**2
        return (p * c * c + q * s * s, (p - q) * c * s, p * s * s + q * c * c)

    @cached_property
    @_equation("EQ-MEAS-CONF-050")
    def _half_width(self) -> float:
        """Return the half-extent in the first coordinate.

        Returns:
            ``sqrt(b22 / det B)``.

        References:
            [EQ-MEAS-CONF-050].

        """
        b11, b12, b22 = self._shape
        return math.sqrt(b22 / (b11 * b22 - b12 * b12))

    @property
    @_equation("EQ-MEAS-CONF-053")
    def area(self) -> float:
        """Return the area ``pi a b``.

        Returns:
            The area.

        References:
            [EQ-MEAS-CONF-053].

        """
        return math.pi * self.semi_major * self.semi_minor

    @_equation("EQ-MEAS-CONF-050")
    def x_range(self) -> tuple[float, float]:
        """Return the smallest and largest abscissa.

        Returns:
            ``(x_min, x_max)``.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        w = self._half_width
        return (self.center[0] - w, self.center[0] + w)

    @_equation("EQ-MEAS-CONF-050")
    def bounds(self) -> tuple[float, float, float, float]:
        """Return the bounding box ``(x_min, x_max, y_min, y_max)``.

        Returns:
            The extreme coordinates, ``sqrt(b11 / det B)`` being the
            half-extent in the second coordinate.

        References:
            [EQ-MEAS-CONF-050]. The half-extents follow from the inverse of
            the shape matrix.

        """
        b11, b12, b22 = self._shape
        h = math.sqrt(b11 / (b11 * b22 - b12 * b12))
        w = self._half_width
        cx, cy = self.center
        return (cx - w, cx + w, cy - h, cy + h)

    @_equation("EQ-MEAS-CONF-050")
    def pieces(self, lo: float, hi: float) -> list[_Piece]:
        """Return the smooth piece of the section functions on ``[lo, hi]``.

        With ``x = c_x + a sin(theta)`` the ends of the section at ``x`` are
        ``c_y + (-b12 dx +- sqrt(b22) cos(theta)) / b22`` (derived here).

        Args:
            lo: Left clip of the abscissa.
            hi: Right clip of the abscissa.

        Returns:
            A list with one piece, or none when the clip misses the ellipse.

        References:
            [EQ-MEAS-CONF-050].

        """
        cx, cy = self.center
        _, b12, b22 = self._shape
        a = self._half_width
        t0 = math.asin(max(-1.0, min(1.0, (lo - cx) / a)))
        t1 = math.asin(max(-1.0, min(1.0, (hi - cx) / a)))
        if t1 <= t0:
            return []
        root = math.sqrt(b22)

        def g(t: float) -> tuple[float, float, float, float]:
            """Return the abscissa, its derivative and the section ends.

            References:
                [EQ-MEAS-CONF-050].

            """
            dx = a * math.sin(t)
            mid = cy - b12 * dx / b22
            half = math.cos(t) / root
            return (cx + dx, a * math.cos(t), mid - half, mid + half)

        return [(t0, t1, g, a, (abs(b12) * a + root) / b22)]

    @_equation("EQ-MEAS-CONF-050")
    def contains(self, x: float, y: float) -> bool:
        """Return whether a point is in the closed ellipse.

        Args:
            x: Abscissa.
            y: Ordinate.

        Returns:
            ``True`` if the point is inside or on the boundary.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

        """
        known_number(x, "x")
        known_number(y, "y")
        b11, b12, b22 = self._shape
        dx, dy = x - self.center[0], y - self.center[1]
        return b11 * dx * dx + 2.0 * b12 * dx * dy + b22 * dy * dy <= 1.0

    @_equation("EQ-MEAS-CONF-053")
    def boundary_point(self, u: float) -> Point:
        """Return the boundary point at fraction ``u`` of the parameter circle.

        Args:
            u: Fraction in ``[0, 1)`` of the angle ``p``.

        Returns:
            The point ``c + a cos(p) u1 + b sin(p) u2``.

        References:
            [EQ-MEAS-CONF-053].

        """
        p = 2.0 * math.pi * (u % 1.0)
        c, s = math.cos(self.angle), math.sin(self.angle)
        ex, ey = self.semi_major * math.cos(p), self.semi_minor * math.sin(p)
        return (self.center[0] + c * ex - s * ey, self.center[1] + s * ex + c * ey)

    @_equation("EQ-MEAS-CONF-053")
    def scaled(self, factor: float, about: Point | None = None) -> Ellipse:
        """Return the ellipse shrunk or stretched about a point.

        Args:
            factor: Positive factor.
            about: Fixed point; defaults to the centre.

        Returns:
            The image under ``p -> about + factor (p - about)``.

        Raises:
            ValueError: If ``factor`` is not positive.

        References:
            [EQ-MEAS-CONF-053].

        """
        if not factor > 0.0:
            raise ValueError("factor must be positive")
        px, py = self.center if about is None else _pair(about, "about")
        cx, cy = self.center
        return Ellipse(
            (px + factor * (cx - px), py + factor * (cy - py)),
            factor * self.semi_major,
            factor * self.semi_minor,
            self.angle,
        )

    @_equation("EQ-MEAS-CONF-053")
    def reference_point(self) -> Point:
        """Return the default fixed point of a homothety, the centre.

        Returns:
            The centre.

        References:
            [EQ-MEAS-CONF-053]. No mathematical equation is evaluated.

        """
        return self.center


Region = ConvexPolygon | Ellipse


# --------------------------------------------------- region probabilities


@_equation("EQ-MEAS-CONF-050")
def _step(sx: float, cs: float, beta: float, piece: _Piece) -> float:
    """Return the panel width in the parameter of a piece.

    Args:
        sx: Standard deviation of the first coordinate.
        cs: Conditional standard deviation of the second.
        beta: Regression slope of the second on the first.
        piece: The piece.

    Returns:
        The largest width at which the abscissa moves by two standard
        deviations and the argument of the distribution function by two.

    References:
        [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

    """
    dxdt, dydt = piece[3], piece[4]
    return min(_WIDTH * sx / dxdt, _WIDTH * cs / max(dydt + abs(beta) * dxdt, 1e-12))


@_equation("EQ-MEAS-CONF-050")
def _mass(
    region: Region,
    mean: Point,
    cov: Matrix,
    order: int,
    refine: int,
) -> float:
    """Return ``P(X in region)`` for ``X ~ N(mean, cov)``.

    Args:
        region: Convex region.
        mean: Mean of ``X``.
        cov: Positive definite covariance.
        order: Nodes per panel.
        refine: Multiplier of the number of panels.

    Returns:
        The probability.

    References:
        [EQ-MEAS-CONF-050].

    """
    mx, my = mean
    sxx, sxy, syy = cov[0][0], cov[0][1], cov[1][1]
    sx = math.sqrt(sxx)
    beta = sxy / sxx
    cs = math.sqrt(syy - sxy * sxy / sxx)
    lo, hi = mx - _TRUNCATION * sx, mx + _TRUNCATION * sx
    ymin, ymax = region.bounds()[2:]
    reach = _TRUNCATION * math.sqrt(syy)
    if my < ymin - reach or my > ymax + reach:
        return 0.0
    total = []
    for piece in region.pieces(lo, hi):
        t0, t1, g = piece[0], piece[1], piece[2]

        def f(t: float, g: Callable[..., tuple[float, ...]] = g) -> float:
            """Return the integrand of the slice integral.

            References:
                [EQ-MEAS-CONF-050].

            """
            x, w, ylo, yhi = g(t)
            z = (x - mx) / sx
            cm = my + beta * (x - mx)
            return (
                w
                * math.exp(-0.5 * z * z)
                / (_SQRT_2PI * sx)
                * (_CDF((yhi - cm) / cs) - _CDF((ylo - cm) / cs))
            )

        panels = min(
            _MAX_PANELS * refine,
            max(1, math.ceil(refine * (t1 - t0) / _step(sx, cs, beta, piece))),
        )
        total.append(_composite(f, t0, t1, order, panels))
    return min(1.0, max(0.0, math.fsum(total)))


@_equation("EQ-MEAS-CONF-050")
@_scientific_method(
    "uncertis.region_probability", operation="engineering.conformity.region_mass"
)
def region_probability(
    region: Region,
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    order: int = 12,
    refine: int = 1,
) -> float:
    """Return the probability that a bivariate normal vector lies in a region.

    ``P = int phi_x(x) [Phi((y_high(x) - m(x)) / s) - Phi((y_low(x) - m(x)) / s)]
    dx`` over the abscissae of the region, truncated at 8 standard deviations
    of the first coordinate (an omission below ``1.3e-15``), with ``m(x)`` and
    ``s`` the conditional mean and standard deviation of the second coordinate
    [EQ-MEAS-CONF-050].

    Args:
        region: A :class:`ConvexPolygon` or an :class:`Ellipse`.
        mean: Mean of the vector.
        covariance: Positive definite 2 by 2 covariance.
        order: Gauss-Legendre nodes per panel.
        refine: Multiplier of the number of panels (a convergence check:
            the value should not change when it is doubled).

    Returns:
        The probability in ``[0, 1]``.

    Raises:
        ValueError: If the covariance is not positive definite, a size is
            wrong or ``order`` or ``refine`` is not positive.

    References:
        [EQ-MEAS-CONF-050].

    """
    if order < 2 or refine < 1:
        raise ValueError("order must be at least 2 and refine at least 1")
    return _mass(
        region, _pair(mean, "mean"), _matrix(covariance, "covariance"), order, refine
    )


# -------------------------------------------------------- specific risks


@dataclass(frozen=True)
class RegionSpecificRisk:
    """Specific conformance probability and risks for one reading.

    Args:
        posterior_mean: Posterior mean of the true value.
        posterior_covariance: Posterior covariance (the same for every
            reading).
        conform_probability: ``P(q in T | y)``.
        consumer_risk: ``1 - P(q in T | y)``, the risk of accepting this
            reading.
        producer_risk: ``P(q in T | y)``, the risk of rejecting it.
        accepted: Whether ``y`` lies in the acceptance region (``None`` when
            none was given).
        risk_resolution: Absolute error that ``consumer_risk`` may carry. A
            rectangle under an uncorrelated posterior is evaluated as the
            complement of a product of side probabilities, accurate in
            relative terms down to the smallest representable risk; any other
            region comes from a quadrature whose absolute resolution is about
            ``2e-15``, and a ``consumer_risk`` not above this value is not
            resolved.

    References:
        [EQ-MEAS-CONF-051].

    """

    posterior_mean: Point
    posterior_covariance: Matrix
    conform_probability: float
    consumer_risk: float
    producer_risk: float
    accepted: bool | None
    risk_resolution: float = 0.0


@_equation("EQ-MEAS-CONF-051")
def _posterior(
    prior_mean: Point | None, prior_cov: Matrix | None, error_cov: Matrix
) -> tuple[Matrix, Matrix, Point]:
    """Return the posterior covariance and the map from a reading to its mean.

    Args:
        prior_mean: Prior mean (``None`` for a flat prior).
        prior_cov: Prior covariance (``None`` for a flat prior).
        error_cov: Error covariance.

    Returns:
        ``(S, K, b)`` with posterior mean ``K y + b``,
        ``S = (Sq^-1 + Se^-1)^-1``, ``K = S Se^-1`` and ``b = S Sq^-1 mu``
        (``S = Se``, ``K = I``, ``b = 0`` for a flat prior).

    References:
        [EQ-MEAS-CONF-051].

    """
    if prior_cov is None or prior_mean is None:
        return error_cov, ((1.0, 0.0), (0.0, 1.0)), (0.0, 0.0)
    pq, pe = _inverse(prior_cov), _inverse(error_cov)
    s = _inverse(
        (
            (pq[0][0] + pe[0][0], pq[0][1] + pe[0][1]),
            (pq[1][0] + pe[1][0], pq[1][1] + pe[1][1]),
        )
    )
    k = _mul(s, pe)
    sq = _mul(s, pq)
    b = (
        sq[0][0] * prior_mean[0] + sq[0][1] * prior_mean[1],
        sq[1][0] * prior_mean[0] + sq[1][1] * prior_mean[1],
    )
    return s, k, b


@_equation("EQ-MEAS-CONF-051")
def _prepare(
    prior_mean: Sequence[float] | None,
    prior_covariance: Sequence[Sequence[float]] | None,
    error_covariance: Sequence[Sequence[float]],
) -> tuple[Point | None, Matrix | None, Matrix]:
    """Validate the prior and the error covariance.

    Args:
        prior_mean: Prior mean or ``None``.
        prior_covariance: Prior covariance or ``None``.
        error_covariance: Error covariance.

    Returns:
        The validated values.

    Raises:
        ValueError: If exactly one of the prior mean and covariance is given
            or a value is invalid.

    References:
        [EQ-MEAS-CONF-051]. No mathematical equation is evaluated.

    """
    if (prior_mean is None) != (prior_covariance is None):
        raise ValueError("give both prior_mean and prior_covariance or neither")
    pm = None if prior_mean is None else _pair(prior_mean, "prior_mean")
    pc = (
        None
        if prior_covariance is None
        else _matrix(prior_covariance, "prior_covariance")
    )
    return pm, pc, _matrix(error_covariance, "error_covariance")


@_equation("EQ-MEAS-CONF-051")
def _rectangle_split(
    region: Region, mean: Point, cov: Matrix
) -> tuple[float, float] | None:
    """Return ``(P(inside), P(outside))`` of an axis-parallel rectangle, if exact.

    For a rectangle and an uncorrelated normal law the probability is a
    product of one-dimensional interval probabilities, and the probability of
    the complement is ``1 - prod(1 - q_i)`` with the side complements ``q_i``
    taken from tail probabilities, evaluated as
    ``-expm1(sum(log1p(-q_i)))`` [EQ-MEAS-CONF-051].

    Args:
        region: The region.
        mean: Mean of the normal vector.
        cov: Positive definite covariance.

    Returns:
        ``(inside, outside)``, or ``None`` when the region is not an
        axis-parallel rectangle or the covariance has a non-zero
        off-diagonal entry.

    References:
        [EQ-MEAS-CONF-051].

    """
    if not isinstance(region, ConvexPolygon) or cov[0][1] != 0.0 or cov[1][0] != 0.0:
        return None
    vertices = region.vertices
    xs = sorted({v[0] for v in vertices})
    ys = sorted({v[1] for v in vertices})
    if len(vertices) != 4 or len(xs) != 2 or len(ys) != 2:
        return None
    if {(x, y) for x in xs for y in ys} != set(vertices):
        return None
    inside = 1.0
    log_keep = 0.0
    full = False
    for (lo, hi), m, var in ((xs, mean[0], cov[0][0]), (ys, mean[1], cov[1][1])):
        side_in, side_out = _conformance_split(m, math.sqrt(var), lo, hi)
        inside *= side_in
        if side_out >= 1.0:
            full = True
        else:
            log_keep += math.log1p(-side_out)
    return inside, (1.0 if full else -math.expm1(log_keep))


@_equation("EQ-MEAS-CONF-051")
def _mass_and_complement(
    region: Region, mean: Point, cov: Matrix, order: int
) -> tuple[float, float, float]:
    """Return ``P(X in region)``, ``P(X not in region)`` and its resolution.

    Args:
        region: Convex region.
        mean: Mean of ``X``.
        cov: Positive definite covariance.
        order: Nodes per panel.

    Returns:
        The probability, the probability of the complement and the absolute
        error the complement may carry. An axis-parallel rectangle under an
        uncorrelated law has the closed form of :func:`_rectangle_split`;
        otherwise the complement is ``1 - P`` with the resolution of the
        quadrature.

    References:
        [EQ-MEAS-CONF-051].

    """
    split = _rectangle_split(region, mean, cov)
    if split is not None:
        return split[0], split[1], 4.0 * _EPS * split[1]
    p = _mass(region, mean, cov, order, 1)
    return p, 1.0 - p, _QUADRATURE_RESOLUTION


@_equation("EQ-MEAS-CONF-051")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1.1 and 9.3.2, Eq. (4)",
    review="equation_read",
    relation="background",
    note=(
        "Conditional tolerance-region mass generalizes the guide's scalar "
        "conformance probability."
    ),
)
@_scientific_method(
    "uncertis.region_specific_risk", operation="engineering.conformity.specific_risk"
)
def region_specific_risk(
    reading: Sequence[float],
    tolerance: Region,
    error_covariance: Sequence[Sequence[float]],
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    acceptance: Region | None = None,
    order: int = 12,
) -> RegionSpecificRisk:
    """Return the specific conformance probability and risks of a reading.

    The posterior of the true value is ``N(K y + b, S)`` with
    ``S = (Sigma_q^-1 + Sigma_e^-1)^-1``; without a prior it is
    ``N(y, Sigma_e)``. The specific consumer's risk is ``1 - P(q in T | y)``
    and the producer's is ``P(q in T | y)`` [EQ-MEAS-CONF-051]. For a
    rectangle and an uncorrelated posterior the consumer's risk is the
    complement of a product of side probabilities, taken from tail
    probabilities, so it keeps its relative accuracy far into the tail;
    otherwise it is ``1 - P`` and ``risk_resolution`` gives its absolute
    resolution.

    Args:
        reading: The reading ``y``.
        tolerance: Tolerance region ``T``.
        error_covariance: Covariance of the reading error.
        prior_mean: Prior mean of the true value, or ``None`` for a flat prior.
        prior_covariance: Prior covariance, or ``None`` for a flat prior.
        acceptance: Optional acceptance region, only to set ``accepted``.
        order: Gauss-Legendre nodes per panel.

    Returns:
        The posterior, the conformance probability and the two risks.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CONF-051], [REF-JCGM-106-2012, Sections 7.1.1 and 9.3.2, Eq. (4)].

    """
    integer_at_least(order, "order", 0)
    y = _pair(reading, "reading")
    pm, pc, se = _prepare(prior_mean, prior_covariance, error_covariance)
    s, k, b = _posterior(pm, pc, se)
    m = (k[0][0] * y[0] + k[0][1] * y[1] + b[0], k[1][0] * y[0] + k[1][1] * y[1] + b[1])
    p, complement, resolution = _mass_and_complement(tolerance, m, s, order)
    return RegionSpecificRisk(
        m,
        s,
        p,
        complement,
        p,
        None if acceptance is None else acceptance.contains(*y),
        resolution,
    )


# --------------------------------------------------------- global risks


@dataclass(frozen=True)
class RegionGlobalRisks:
    """Global consumer's and producer's risks of an acceptance region.

    Args:
        consumer_risk: ``P(accept and not conform)``, a difference of two
            probabilities; a value not above about ``5e-15`` is not resolved
            (see :func:`region_global_risks`).
        producer_risk: ``P(reject and conform)``, in the same way.
        probability_accept: ``P(y in A)``.
        probability_conform: ``P(q in T)``.
        accept_and_conform: ``P(y in A and q in T)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the item is never accepted).
        error_estimate: Absolute difference of the consumer's risk to the one
            at twice the number of panels, or ``nan`` when not requested.

    References:
        [EQ-MEAS-CONF-052].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_conform: float
    accept_and_conform: float
    conditional_consumer_risk: float
    error_estimate: float


@_equation("EQ-MEAS-CONF-052")
def _joint(
    acceptance: Region,
    tolerance: Region,
    mean: Point,
    sq: Matrix,
    se: Matrix,
    order: int,
    refine: int,
) -> float:
    """Return ``P(y in A and q in T)`` by the nested rule.

    Args:
        acceptance: Acceptance region ``A``.
        tolerance: Tolerance region ``T``.
        mean: Prior mean of the true value.
        sq: Prior covariance.
        se: Error covariance.
        order: Nodes per panel.
        refine: Multiplier of the number of panels.

    Returns:
        ``int_A f_y(y) P(q in T | y) dy``.

    References:
        [EQ-MEAS-CONF-052].

    """
    sy = (
        (sq[0][0] + se[0][0], sq[0][1] + se[0][1]),
        (sq[1][0] + se[1][0], sq[1][1] + se[1][1]),
    )
    s, k, b = _posterior(mean, sq, se)
    kmax = max(abs(k[i][j]) for i in range(2) for j in range(2))
    post_sd = math.sqrt(min(s[0][0], s[1][1]))
    tied = post_sd / max(kmax, 1e-300)
    sx = math.sqrt(sy[0][0])
    beta = sy[0][1] / sy[0][0]
    cs = math.sqrt(sy[1][1] - sy[0][1] ** 2 / sy[0][0])
    lo, hi = mean[0] - _TRUNCATION * sx, mean[0] + _TRUNCATION * sx
    total = []
    for piece in acceptance.pieces(lo, hi):
        t0, t1, g = piece[0], piece[1], piece[2]
        dxdt, dydt = piece[3], piece[4]

        def outer(t: float, g: Callable[..., tuple[float, ...]] = g) -> float:
            """Return the density of ``y_1`` times the inner integral.

            References:
                [EQ-MEAS-CONF-052].

            """
            x, w, ylo, yhi = g(t)
            cm = mean[1] + beta * (x - mean[0])
            a, c = max(ylo, cm - _TRUNCATION * cs), min(yhi, cm + _TRUNCATION * cs)

            def inner(y: float) -> float:
                """Return the conditional density of ``y_2`` times ``P(T | y)``.

                References:
                    [EQ-MEAS-CONF-052].

                """
                z = (y - cm) / cs
                m = (
                    k[0][0] * x + k[0][1] * y + b[0],
                    k[1][0] * x + k[1][1] * y + b[1],
                )
                return (
                    math.exp(-0.5 * z * z)
                    / (_SQRT_2PI * cs)
                    * _mass(tolerance, m, s, order, 1)
                )

            if c <= a:
                return 0.0
            panels = min(
                _MAX_PANELS * refine,
                max(1, math.ceil(refine * (c - a) / (_WIDTH * min(cs, tied)))),
            )
            z0 = (x - mean[0]) / sx
            return (
                w
                * math.exp(-0.5 * z0 * z0)
                / (_SQRT_2PI * sx)
                * _composite(inner, a, c, order, panels)
            )

        step = min(
            _WIDTH * sx / dxdt,
            _WIDTH * tied / dxdt,
            _WIDTH * cs / max(dydt + abs(beta) * dxdt, 1e-12),
        )
        panels = min(_MAX_PANELS * refine, max(1, math.ceil(refine * (t1 - t0) / step)))
        total.append(_composite(outer, t0, t1, order, panels))
    return min(1.0, max(0.0, math.fsum(total)))


@_equation("EQ-MEAS-CONF-050")
@_equation("EQ-MEAS-CONF-052")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "Integrates the same joint risk events over a multidimensional "
        "acceptance region."
    ),
)
@_scientific_method(
    "uncertis.region_global_risks", operation="engineering.conformity.global_risks"
)
def region_global_risks(
    tolerance: Region,
    acceptance: Region,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    *,
    order: int = 12,
    estimate_error: bool = False,
) -> RegionGlobalRisks:
    """Return the global risks of accepting when the reading is in a region.

    ``P(accept) = P(y in A)`` and ``P(conform) = P(q in T)`` are region
    probabilities [EQ-MEAS-CONF-050] of ``N(mu, Sigma_q + Sigma_e)`` and
    ``N(mu, Sigma_q)``; ``P(accept and conform) = int_A f_y(y) P(q in T | y)
    dy`` is evaluated by the nested rule of [EQ-MEAS-CONF-052]. The consumer's
    risk is ``P(accept) - P(accept and conform)`` and the producer's is
    ``P(conform) - P(accept and conform)``.

    Each probability is a quadrature over eight standard deviations, so it
    falls short of its value by up to ``1.3e-15`` per level of integration,
    and the risks are differences of such probabilities: a risk carries an
    absolute error of up to about ``5e-15`` besides the error of the rule,
    and a risk not above that value is not resolved. A small risk far in the
    tail is reported near ``1e-15`` whatever its true size. A difference
    that rounding makes negative is returned as zero. For polygons,
    :func:`~uncertis.engineering.risk.regions.polyhedron.polyhedron_global_risks`
    holds each risk inside bounds that keep their relative accuracy in the
    tail.

    Args:
        tolerance: Tolerance region ``T``.
        acceptance: Acceptance region ``A``.
        prior_mean: Mean of the true values (the process).
        prior_covariance: Covariance of the true values.
        error_covariance: Covariance of the reading error.
        order: Gauss-Legendre nodes per panel.
        estimate_error: If true, repeat with twice the panels and report the
            difference (costs about eight times as much).

    Returns:
        The risks, the underlying probabilities and the error estimate.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CONF-052], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

    """
    mu = _pair(prior_mean, "prior_mean")
    sq = _matrix(prior_covariance, "prior_covariance")
    se = _matrix(error_covariance, "error_covariance")
    sy = (
        (sq[0][0] + se[0][0], sq[0][1] + se[0][1]),
        (sq[1][0] + se[1][0], sq[1][1] + se[1][1]),
    )
    p_acc = _mass(acceptance, mu, sy, order, 1)
    p_conf = _mass(tolerance, mu, sq, order, 1)
    both = _joint(acceptance, tolerance, mu, sq, se, order, 1)
    consumer = max(p_acc - both, 0.0)
    err = float("nan")
    if estimate_error:
        both2 = _joint(acceptance, tolerance, mu, sq, se, order, 2)
        err = abs(both2 - both)
    return RegionGlobalRisks(
        consumer,
        max(p_conf - both, 0.0),
        p_acc,
        p_conf,
        both,
        consumer / p_acc if p_acc > 0.0 else float("nan"),
        err,
    )


# ---------------------------------------------------------- guard band


@dataclass(frozen=True)
class GuardBandedRegion:
    """An acceptance region shrunk until the boundary risk meets a target.

    Args:
        region: The acceptance region (the tolerance region scaled by
            ``scale`` about ``reference``).
        scale: The factor ``s`` in ``(0, 1]``.
        reference: The fixed point of the homothety.
        target: The target for the specific consumer's risk.
        boundary_risk: The largest specific consumer's risk on the boundary
            of ``region`` (equal to ``target`` when ``binding``).
        worst_point: The boundary point where it is attained.
        binding: ``False`` when the tolerance region itself already meets
            the target (``scale = 1``).

    References:
        [EQ-MEAS-CONF-053].

    """

    region: Region
    scale: float
    reference: Point
    target: float
    boundary_risk: float
    worst_point: Point
    binding: bool


@_equation("EQ-MEAS-CONF-053")
def _boundary_max(
    region: Region,
    risk: Callable[[Point], float],
    samples: int,
) -> tuple[float, Point]:
    """Return the largest of ``risk`` on the boundary of a region.

    Args:
        region: Region whose boundary is searched.
        risk: Specific consumer's risk of a reading.
        samples: Number of equally spaced boundary samples.

    Returns:
        The largest value after a golden-section refinement around the best
        sample, and the point.

    References:
        [EQ-MEAS-CONF-053].

    """
    values = [risk(region.boundary_point(i / samples)) for i in range(samples)]
    i = max(range(samples), key=values.__getitem__)
    lo, hi = (i - 1) / samples, (i + 1) / samples
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fc, fd = risk(region.boundary_point(c)), risk(region.boundary_point(d))
    for _ in range(40):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = risk(region.boundary_point(c))
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = risk(region.boundary_point(d))
    u, best = (c, fc) if fc > fd else (d, fd)
    if values[i] >= best:
        return values[i], region.boundary_point(i / samples)
    return best, region.boundary_point(u)


@_equation("EQ-MEAS-CONF-053")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 8.3.1-8.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "The guide supplies the guarded-acceptance principle for intervals; "
        "boundary optimization over a region is local."
    ),
)
@_scientific_method(
    "uncertis.guard_banded_region", operation="engineering.conformity.guard_band"
)
def guard_banded_region(
    tolerance: Region,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    target: float,
    *,
    reference: Sequence[float] | None = None,
    samples: int = 72,
    order: int = 12,
    tolerance_on_scale: float = 1e-10,
) -> GuardBandedRegion:
    """Return the largest shrunk tolerance region meeting a boundary risk.

    The acceptance region is ``A_s = r + s (T - r)``. Its boundary risk
    ``R(s)`` is the largest specific consumer's risk ``1 - P(q in T | y)`` of
    a reading ``y`` on the boundary of ``A_s``; the largest ``s`` in ``(0, 1]``
    with ``R(s) <= target`` is found by bisection on ``R(s) - target``
    (derived here; ``R`` is assumed to fall as ``s`` falls, which is checked at
    the ends and not proved) [EQ-MEAS-CONF-053]. The maximum on a boundary is
    searched on ``samples`` points and refined by golden-section search, so it
    is a numerical maximum, not a bound.

    Args:
        tolerance: Tolerance region ``T`` (a polygon or an ellipse).
        prior_mean: Mean of the true values.
        prior_covariance: Covariance of the true values.
        error_covariance: Covariance of the reading error.
        target: Target of the specific consumer's risk, in ``(0, 1)``.
        reference: Fixed point of the homothety; defaults to the centroid of
            ``T`` (the centre of an ellipse).
        samples: Boundary samples per evaluation, at least 8.
        order: Gauss-Legendre nodes per panel.
        tolerance_on_scale: Width of the bisection interval at which to stop.

    Returns:
        The region, its scale and the risk on its boundary.

    Raises:
        ValueError: If an input is invalid or the target cannot be met even
            by a vanishing region (the risk at the reference point of ``T`` is
            above it).

    References:
        [EQ-MEAS-CONF-053], [REF-JCGM-106-2012, Sections 8.3.1-8.3.2].

    """
    known_number(tolerance_on_scale, "tolerance_on_scale")
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0, 1)")
    if samples < 8:
        raise ValueError("samples must be at least 8")
    mu = _pair(prior_mean, "prior_mean")
    sq = _matrix(prior_covariance, "prior_covariance")
    se = _matrix(error_covariance, "error_covariance")
    s_post, k, b = _posterior(mu, sq, se)
    ref = (
        tolerance.reference_point()
        if reference is None
        else _pair(reference, "reference")
    )

    def consumer(y: Point) -> float:
        """Return the specific consumer's risk of a reading.

        References:
            [EQ-MEAS-CONF-051].

        """
        m = (
            k[0][0] * y[0] + k[0][1] * y[1] + b[0],
            k[1][0] * y[0] + k[1][1] * y[1] + b[1],
        )
        return 1.0 - _mass(tolerance, m, s_post, order, 1)

    def at(scale: float) -> tuple[float, Point, Region]:
        """Return the boundary risk, its point and the region at a scale.

        References:
            [EQ-MEAS-CONF-053].

        """
        region = tolerance.scaled(scale, ref)
        value, point = _boundary_max(region, consumer, samples)
        return value, point, region

    full, point, region = at(1.0)
    if full <= target:
        return GuardBandedRegion(region, 1.0, ref, target, full, point, False)
    low = 1e-6
    if at(low)[0] > target:
        raise ValueError("the target cannot be met by any shrunk region")
    lo, hi = low, 1.0
    while hi - lo > tolerance_on_scale:
        mid = 0.5 * (lo + hi)
        if at(mid)[0] > target:
            hi = mid
        else:
            lo = mid
    value, point, region = at(lo)
    return GuardBandedRegion(region, lo, ref, target, value, point, True)
