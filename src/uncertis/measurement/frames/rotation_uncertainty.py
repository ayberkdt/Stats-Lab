"""Second-order uncertainty of rotated vectors and of chains of uncertain links.

:func:`uncertis.measurement.frames.rotations.rotate_with_attitude_uncertainty` gives
the first-order covariance of a rotated vector. This module keeps the terms of
the next order, so that the result stays usable when the angle standard
deviations are not very small, and composes a chain of frame links, each a
rotation with uncertain small angles followed by a translation with uncertain
components. Everything is derived here and checked in the tests against exact
Gauss-Hermite quadrature, a seeded simulation and an independent route.

- :func:`rotate_with_attitude_uncertainty_second_order`, a closed form for one
  rotation: with ``exp([t]x) y = y + t x y + 1/2 t x (t x y) + ...`` the mean
  shifts by ``1/2 (S - tr(S) I) y`` and the covariance gains the terms of
  order four in the angles built from the Gaussian fourth moments
  [EQ-MEAS-TIME-050], [EQ-MEAS-TIME-051].
- :class:`UncertainLink` and :func:`propagate_through_links`, the mean and the
  covariance of a point carried through a chain of links, to first and to
  second order, by truncated polynomial arithmetic in the uncertain angles and
  translations and Gaussian moments of the joint covariance, independent or
  correlated between links [EQ-MEAS-TIME-052], [EQ-MEAS-TIME-053].

The order of a term is counted in the small quantities together (the angles,
the translation errors and the error of the point), so "second order" means
the terms of total degree up to four in the covariance and two in the mean.

References:
    [REF-JCGM-100-2008]. Equations [EQ-MEAS-TIME-050], [EQ-MEAS-TIME-051],
    [EQ-MEAS-TIME-052], [EQ-MEAS-TIME-053].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.frames.rotations import Quaternion, skew
from uncertis.measurement.frames.time_frames import FramedVector, FrameRotation
from uncertis.numerics.linalg import matmul, transpose

__all__ = [
    "PropagatedPoint",
    "UncertainLink",
    "propagate_through_links",
    "rotate_with_attitude_uncertainty_second_order",
]

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]
Poly = dict[tuple[int, ...], float]
_MAX_DEGREE = 3
_SYMMETRY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class PropagatedPoint:
    """The mean and covariance of a transformed point to a stated order.

    Attributes:
        mean: Mean of the transformed point.
        covariance: Covariance of the transformed point to the order used.
        first_order_covariance: The first-order covariance ``J S J^T``.
        nominal: The value at zero error (the first-order mean).
        order: ``1`` or ``2``, the order of ``mean`` and ``covariance``.
        frame: Frame label of the result.
        unit: Unit symbol of the components.

    References:
        [EQ-MEAS-TIME-051], [EQ-MEAS-TIME-053]. No mathematical equation is
        evaluated.

    """

    mean: Vector
    covariance: Matrix
    first_order_covariance: Matrix
    nominal: Vector
    order: int
    frame: str
    unit: str

    @property
    @_equation("EQ-MEAS-TIME-051")
    def mean_shift(self) -> Vector:
        """Return ``mean - nominal``, the shift caused by the curvature.

        Returns:
            The componentwise difference, zero at first order.

        References:
            [EQ-MEAS-TIME-051]. No mathematical equation is evaluated.

        """
        return tuple(m - n for m, n in zip(self.mean, self.nominal, strict=True))

    @property
    @_equation("EQ-MEAS-TIME-051")
    def covariance_correction(self) -> Matrix:
        """Return ``covariance - first_order_covariance``.

        This is the error of the first-order covariance that the higher
        terms remove.

        Returns:
            The difference matrix, zero at first order.

        References:
            [EQ-MEAS-TIME-051]. No mathematical equation is evaluated.

        """
        return tuple(
            tuple(a - b for a, b in zip(r1, r2, strict=True))
            for r1, r2 in zip(self.covariance, self.first_order_covariance, strict=True)
        )

    @property
    @_equation("EQ-MEAS-TIME-051")
    def relative_covariance_correction(self) -> float:
        """Return the Frobenius norm of the correction over that of ``J S J^T``.

        Returns:
            The size of the first-order error of the covariance, relative.
            Zero when the first-order covariance is zero and so is the
            correction; infinite when only the first-order part is zero.

        References:
            [EQ-MEAS-TIME-051].

        """
        num = math.sqrt(sum(v * v for row in self.covariance_correction for v in row))
        den = math.sqrt(sum(v * v for row in self.first_order_covariance for v in row))
        if den == 0.0:
            return 0.0 if num == 0.0 else math.inf
        return num / den

    @_equation("EQ-MEAS-TIME-053")
    def to_framed(self) -> FramedVector:
        """Return the mean and covariance as a :class:`FramedVector`.

        Returns:
            The vector in ``frame`` with the covariance of this order.

        References:
            [EQ-MEAS-TIME-053]. No mathematical equation is evaluated.

        """
        return FramedVector(self.mean, self.frame, self.unit, self.covariance)


@dataclass(frozen=True)
class UncertainLink:
    """A frame link: a rotation, then a translation, both uncertain.

    The link maps a point of the source frame to the target frame by
    ``p' = G R p + t`` when the angle error is in the target frame (or
    ``p' = R G p + t`` when it is in the source frame), with
    ``G = exp([theta]x)``, ``theta`` the small-angle error and ``t`` the
    translation including its error. The parameters are ordered
    ``(theta_1, theta_2, theta_3, tau_1, tau_2, tau_3)``, with ``tau`` the
    error of the translation.

    Attributes:
        rotation: The nominal rotation ``source -> target``.
        translation: Nominal translation in the target frame.
        covariance: Optional 6 x 6 covariance of the link parameters
            (``None`` for a link with no uncertainty of its own); not used
            when a joint covariance is given to
            :func:`propagate_through_links`.

    Raises:
        ValueError: If the translation is not three finite numbers or the
            covariance is not a symmetric 6 x 6 matrix with a non-negative
            diagonal.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """

    rotation: FrameRotation
    translation: Vector = (0.0, 0.0, 0.0)
    covariance: Matrix | None = None

    @_equation("EQ-MEAS-TIME-052")
    def __post_init__(self) -> None:
        """Validate the translation and the covariance.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

        """
        if len(self.rotation.matrix) != 3:
            raise ValueError("a link rotation must be 3 x 3")
        trans = tuple(
            require_finite_real(v, name="translation") for v in self.translation
        )
        if len(trans) != 3:
            raise ValueError("translation must have three components")
        object.__setattr__(self, "translation", trans)
        if self.covariance is not None:
            object.__setattr__(
                self, "covariance", _checked_covariance(self.covariance, 6, "link")
            )


@_equation("EQ-MEAS-TIME-052")
def _checked_covariance(
    matrix: Sequence[Sequence[float]], size: int, name: str
) -> Matrix:
    """Return a symmetric covariance of the given size as a tuple of tuples.

    Args:
        matrix: Candidate matrix.
        size: Required dimension.
        name: Name used in error messages.

    Returns:
        The validated matrix.

    Raises:
        ValueError: If it is not ``size`` x ``size``, not finite, not
            symmetric or has a negative variance.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    cov = tuple(
        tuple(require_finite_real(v, name=f"{name} covariance") for v in row)
        for row in matrix
    )
    if len(cov) != size or any(len(row) != size for row in cov):
        raise ValueError(f"{name} covariance must be {size} x {size}")
    scale = max(abs(v) for row in cov for v in row) or 1.0
    for i in range(size):
        if cov[i][i] < 0.0:
            raise ValueError(f"{name} covariance has a negative variance")
        for j in range(i):
            if abs(cov[i][j] - cov[j][i]) > _SYMMETRY_TOLERANCE * scale:
                raise ValueError(f"{name} covariance must be symmetric")
    return cov


@_equation("EQ-MEAS-TIME-050")
def _vec3(values: Sequence[float], name: str) -> Vector:
    """Return three finite floats.

    Args:
        values: Candidate components.
        name: Name used in error messages.

    Returns:
        The components as a tuple.

    Raises:
        ValueError: If there are not exactly three finite components.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(v, name=name) for v in values)
    if len(out) != 3:
        raise ValueError(f"{name} must have three components")
    return out


@_equation("EQ-MEAS-TIME-050")
def _mat_vec(a: Matrix, v: Vector) -> Vector:
    """Return the product ``a v``.

    Args:
        a: 3 x 3 matrix.
        v: Three-vector.

    Returns:
        ``a v``.

    References:
        [EQ-MEAS-TIME-050].

    """
    return tuple(sum(a[i][j] * v[j] for j in range(3)) for i in range(3))


@_equation("EQ-MEAS-TIME-050")
def _madd(a: Matrix, b: Matrix) -> Matrix:
    """Return ``a + b`` entrywise.

    Args:
        a: First matrix.
        b: Second matrix of the same shape.

    Returns:
        The sum.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(p + q for p, q in zip(r1, r2, strict=True))
        for r1, r2 in zip(a, b, strict=True)
    )


@_equation("EQ-MEAS-TIME-050")
def _mscale(a: Matrix, factor: float) -> Matrix:
    """Return ``factor * a``.

    Args:
        a: Matrix.
        factor: Scalar.

    Returns:
        The scaled matrix.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return tuple(tuple(factor * v for v in row) for row in a)


@_equation("EQ-MEAS-TIME-050")
def _sym(a: Matrix) -> Matrix:
    """Return ``(a + a^T) / 2``.

    Args:
        a: Square matrix.

    Returns:
        The symmetric part.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    n = len(a)
    return tuple(tuple(0.5 * (a[i][j] + a[j][i]) for j in range(n)) for i in range(n))


@_equation("EQ-MEAS-TIME-050")
def _identity() -> Matrix:
    """Return the 3 x 3 identity.

    Returns:
        The identity matrix.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@_equation("EQ-MEAS-TIME-050")
def _trace(a: Matrix) -> float:
    """Return the trace of a square matrix.

    Args:
        a: Square matrix.

    Returns:
        The sum of the diagonal.

    References:
        [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

    """
    return sum(a[i][i] for i in range(len(a)))


@_equation("EQ-MEAS-TIME-050")
@_equation("EQ-MEAS-TIME-051")
def _single_rotation_moments(
    y0: Vector, theta_cov: Matrix, point_cov: Matrix | None
) -> tuple[Vector, Matrix, Matrix]:
    """Return the second-order mean shift and covariances of ``exp([t]x)(y0 + e)``.

    With ``t ~ N(0, S)`` and ``e ~ N(0, P)`` independent, ``y = exp([t]x)
    (y0 + e)``; the terms are those of total degree up to two in the mean and
    four in the covariance (derived here, see [EQ-MEAS-TIME-050] and
    [EQ-MEAS-TIME-051]).

    Args:
        y0: Nominal vector.
        theta_cov: Symmetric 3 x 3 covariance ``S`` of the angles.
        point_cov: Covariance ``P`` of the vector, or ``None``.

    Returns:
        ``(mean shift, first-order covariance, second-order covariance)``.

    References:
        [EQ-MEAS-TIME-050], [EQ-MEAS-TIME-051].

    """
    s = theta_cov
    tr_s = _trace(s)
    ident = _identity()
    # E[K^2] = E[t t^T - |t|^2 I] = S - tr(S) I, with K = [t]x.
    ek2 = _madd(s, _mscale(ident, -tr_s))
    shift = tuple(0.5 * v for v in _mat_vec(ek2, y0))
    a = _mscale(skew(y0), -1.0)  # t x y0 = -[y0]x t = A t
    first = matmul(matmul(a, s), transpose(a))
    # Q_a = 1/2 t^T B_a t with B_a symmetric; Cov(Q_a, Q_b) = 1/2 tr(B_a S B_b S).
    bmat = []
    for idx in range(3):
        rows = []
        for i in range(3):
            row = []
            for j in range(3):
                value = 0.5 * ((1.0 if idx == i else 0.0) * y0[j])
                value += 0.5 * ((1.0 if idx == j else 0.0) * y0[i])
                value -= (1.0 if i == j else 0.0) * y0[idx]
                row.append(value)
            rows.append(tuple(row))
        bmat.append(tuple(rows))
    cov_qq = tuple(
        tuple(
            0.5 * _trace(matmul(matmul(matmul(bmat[p], s), bmat[q]), s))
            for q in range(3)
        )
        for p in range(3)
    )
    # Cubic term C = -(1/6) |t|^2 A t; Cov(L, C) + Cov(C, L) =
    # -(1/3) A (tr(S) S + 2 S^2) A^T.
    inner = _madd(_mscale(s, tr_s), _mscale(matmul(s, s), 2.0))
    cov_lc = _mscale(matmul(matmul(a, inner), transpose(a)), -1.0 / 3.0)
    second = _madd(_madd(first, cov_qq), cov_lc)
    if point_cov is not None:
        # E[G P G^T] = P + E[K P K^T] + 1/2 (E[K^2] P + P E[K^2]^T).
        total: Matrix = point_cov
        basis = tuple(
            skew(tuple(1.0 if k == i else 0.0 for k in range(3))) for i in range(3)
        )
        pairs = [
            [matmul(matmul(basis[i], point_cov), transpose(basis[j])) for j in range(3)]
            for i in range(3)
        ]
        ekpk = tuple(
            tuple(
                sum(s[i][j] * pairs[i][j][p][q] for i in range(3) for j in range(3))
                for q in range(3)
            )
            for p in range(3)
        )
        total = _madd(total, ekpk)
        half = _mscale(matmul(ek2, point_cov), 0.5)
        total = _madd(total, _madd(half, transpose(half)))
        first = _madd(first, point_cov)
        second = _madd(second, total)
    return shift, first, second


@_equation("EQ-MEAS-TIME-050")
@_equation("EQ-MEAS-TIME-051")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, NOTE",
    review="locator_checked",
    relation="background",
    note=(
        "The scalar Taylor note in Section 5.1.2 does not establish this vector "
        "second-order rotation moment treatment. Locator read in the archived "
        "open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.rotate_with_attitude_uncertainty_second_order",
    operation="measurement.frames.attitude_uncertainty_propagation",
)
def rotate_with_attitude_uncertainty_second_order(
    quaternion: Quaternion,
    vector: FramedVector,
    attitude_covariance: Sequence[Sequence[float]],
    target_frame: str,
    *,
    error_in: str = "target",
) -> PropagatedPoint:
    """Rotate a vector whose rotation has a small-angle error, to second order.

    The true rotation is ``exp([t]x) R`` (angle error ``t`` in the target
    frame) or ``R exp([t]x)`` (in the source frame), ``t ~ N(0, S)``. With
    ``y0 = R x`` (target) or ``x`` (source), ``K = [t]x`` and the expansion
    ``exp(K) = I + K + K^2/2 + K^3/6``:

    - mean ``y0 + 1/2 (S - tr(S) I) y0``;
    - covariance ``[y0]x S [y0]x^T`` plus ``1/2 tr(B_a S B_b S)`` (with
      ``B_a`` the quadratic form of component ``a`` of ``1/2 t x (t x y0)``)
      minus ``1/3 A (tr(S) S + 2 S^2) A^T`` with ``A = -[y0]x`` (the
      cross term of the linear and the cubic term), from the Gaussian fourth
      moments; the covariance of the vector adds ``P + E[K P K^T] +
      1/2 (E[K^2] P + P E[K^2]^T)`` (derived here).

    The first-order part equals
    :func:`uncertis.measurement.frames.rotations.rotate_with_attitude_uncertainty`.
    For the source-frame error the result is rotated by ``R``.

    Args:
        quaternion: The estimated rotation, a unit quaternion.
        vector: Three-component vector in the source frame, with an
            optional covariance.
        attitude_covariance: Symmetric 3 x 3 covariance of ``theta``.
        target_frame: Label of the frame of the result.
        error_in: ``"target"`` or ``"source"``, the frame of ``theta``.

    Returns:
        The second-order mean and covariance, with the first-order
        covariance and the nominal vector for comparison.

    Raises:
        ValueError: If the vector is not three-dimensional, the attitude
            covariance is not a symmetric 3 x 3 matrix with a non-negative
            diagonal, or ``error_in`` is not recognised.

    References:
        [EQ-MEAS-TIME-050], [EQ-MEAS-TIME-051],
        [REF-JCGM-100-2008, Section 5.1.2, NOTE].

    """
    if error_in not in ("target", "source"):
        raise ValueError("error_in must be 'target' or 'source'")
    if len(vector.values) != 3:
        raise ValueError("a three-dimensional vector is required")
    s_theta = _checked_covariance(attitude_covariance, 3, "attitude")
    rot = quaternion.to_matrix()
    s_x = vector.covariance
    if error_in == "target":
        y0 = quaternion.rotate(vector.values)
        point_cov = None if s_x is None else matmul(matmul(rot, s_x), transpose(rot))
        shift, first, second = _single_rotation_moments(y0, s_theta, point_cov)
        nominal = y0
    else:
        shift_s, first_s, second_s = _single_rotation_moments(
            vector.values, s_theta, s_x
        )
        shift = _mat_vec(rot, shift_s)
        first = matmul(matmul(rot, first_s), transpose(rot))
        second = matmul(matmul(rot, second_s), transpose(rot))
        nominal = quaternion.rotate(vector.values)
    mean = tuple(n + d for n, d in zip(nominal, shift, strict=True))
    return PropagatedPoint(
        mean,
        _sym(second),
        _sym(first),
        nominal,
        2,
        target_frame,
        vector.unit,
    )


# ------------------------------------------------------------ polynomials


@_equation("EQ-MEAS-TIME-052")
def _padd(a: Poly, b: Poly, scale: float = 1.0) -> Poly:
    """Return ``a + scale * b`` for sparse polynomials.

    Args:
        a: First polynomial, keys are sorted tuples of variable indices.
        b: Second polynomial.
        scale: Factor applied to ``b``.

    Returns:
        The sum.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    out = dict(a)
    for key, value in b.items():
        out[key] = out.get(key, 0.0) + scale * value
    return out


@_equation("EQ-MEAS-TIME-052")
def _pmul(a: Poly, b: Poly) -> Poly:
    """Return the product of two polynomials truncated at degree three.

    Args:
        a: First polynomial.
        b: Second polynomial.

    Returns:
        The product with the terms of degree above three dropped.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    out: Poly = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            if len(ka) + len(kb) > _MAX_DEGREE:
                continue
            key = tuple(sorted(ka + kb))
            out[key] = out.get(key, 0.0) + va * vb
    return out


@_equation("EQ-MEAS-TIME-052")
def _poly_matmul(
    a: Sequence[Sequence[Poly]], b: Sequence[Sequence[Poly]]
) -> list[list[Poly]]:
    """Return the product of two 3 x 3 matrices of polynomials.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        ``a b`` with truncated polynomial entries.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    return [
        [_sum_polys([_pmul(a[i][k], b[k][j]) for k in range(3)]) for j in range(3)]
        for i in range(3)
    ]


@_equation("EQ-MEAS-TIME-052")
def _sum_polys(items: Sequence[Poly]) -> Poly:
    """Return the sum of several polynomials.

    Args:
        items: The polynomials.

    Returns:
        Their sum.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    out: Poly = {}
    for item in items:
        out = _padd(out, item)
    return out


@_equation("EQ-MEAS-TIME-050")
def _rotation_error_poly(offset: int, active: set[int]) -> list[list[Poly]]:
    """Return ``exp([theta]x)`` truncated at degree three as polynomials.

    Args:
        offset: Index of ``theta_1`` among the variables.
        active: Indices of the variables with a non-zero variance; the others
            are treated as exactly zero.

    Returns:
        The 3 x 3 matrix ``I + K + K^2/2 + K^3/6`` with polynomial entries.

    References:
        [EQ-MEAS-TIME-050].

    """
    var = [offset + 0, offset + 1, offset + 2]

    def lin(index: int, sign: float) -> Poly:
        """Return ``sign * theta_index`` or zero when it is inactive.

        Args:
            index: Variable index.
            sign: Plus or minus one.

        Returns:
            The linear polynomial.

        References:
            [EQ-MEAS-TIME-050]. No mathematical equation is evaluated.

        """
        return {(index,): sign} if index in active else {}

    a, b, c = var
    k = [
        [{}, lin(c, -1.0), lin(b, 1.0)],
        [lin(c, 1.0), {}, lin(a, -1.0)],
        [lin(b, -1.0), lin(a, 1.0), {}],
    ]
    ident: list[list[Poly]] = [
        [{(): 1.0 if i == j else 0.0} for j in range(3)] for i in range(3)
    ]
    k2 = _poly_matmul(k, k)
    k3 = _poly_matmul(k2, k)
    out: list[list[Poly]] = []
    for i in range(3):
        row = []
        for j in range(3):
            term = _padd(ident[i][j], k[i][j])
            term = _padd(term, k2[i][j], 0.5)
            term = _padd(term, k3[i][j], 1.0 / 6.0)
            row.append(term)
        out.append(row)
    return out


@_equation("EQ-MEAS-TIME-052")
def _const_apply(a: Matrix, p: Sequence[Poly]) -> list[Poly]:
    """Return ``a p`` for a constant matrix and a vector of polynomials.

    Args:
        a: Constant 3 x 3 matrix.
        p: Three polynomials.

    Returns:
        The product vector.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    out = []
    for i in range(3):
        acc: Poly = {}
        for j in range(3):
            acc = _padd(acc, p[j], a[i][j])
        out.append(acc)
    return out


@_equation("EQ-MEAS-TIME-052")
def _poly_apply(g: Sequence[Sequence[Poly]], p: Sequence[Poly]) -> list[Poly]:
    """Return ``g p`` for a polynomial matrix and a polynomial vector.

    Args:
        g: 3 x 3 matrix of polynomials.
        p: Three polynomials.

    Returns:
        The product vector, truncated at degree three.

    References:
        [EQ-MEAS-TIME-052]. No mathematical equation is evaluated.

    """
    return [_sum_polys([_pmul(g[i][j], p[j]) for j in range(3)]) for i in range(3)]


@_equation("EQ-MEAS-TIME-053")
def _moment2(cov: Matrix, i: int, j: int) -> float:
    """Return ``E[w_i w_j]`` of a centred Gaussian vector.

    Args:
        cov: Covariance of ``w``.
        i: First index.
        j: Second index.

    Returns:
        ``cov[i][j]``.

    References:
        [EQ-MEAS-TIME-053]. No mathematical equation is evaluated.

    """
    return cov[i][j]


@_equation("EQ-MEAS-TIME-053")
def _moment4(cov: Matrix, i: int, j: int, k: int, m: int) -> float:
    """Return ``E[w_i w_j w_k w_m]`` of a centred Gaussian vector.

    Args:
        cov: Covariance of ``w``.
        i: First index.
        j: Second index.
        k: Third index.
        m: Fourth index.

    Returns:
        The sum of the three pairings of the four indices (Isserlis).

    References:
        [EQ-MEAS-TIME-053].

    """
    return cov[i][j] * cov[k][m] + cov[i][k] * cov[j][m] + cov[i][m] * cov[j][k]


@_equation("EQ-MEAS-TIME-053")
def _by_degree(
    poly: Poly,
) -> tuple[
    float,
    dict[tuple[int, ...], float],
    dict[tuple[int, ...], float],
    dict[tuple[int, ...], float],
]:
    """Split a polynomial into its parts of degree 0, 1, 2 and 3.

    Args:
        poly: Sparse polynomial.

    Returns:
        The constant and the three dictionaries of monomial coefficients.

    References:
        [EQ-MEAS-TIME-053]. No mathematical equation is evaluated.

    """
    parts: list[dict[tuple[int, ...], float]] = [{}, {}, {}, {}]
    for key, value in poly.items():
        if value != 0.0:
            parts[len(key)][key] = value
    return parts[0].get((), 0.0), parts[1], parts[2], parts[3]


@_equation("EQ-MEAS-TIME-052")
@_equation("EQ-MEAS-TIME-053")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "The first-order cross-covariance law underlies the local chain of "
        "coordinate transformations."
    ),
)
@_scientific_method(
    "uncertis.propagate_through_links",
    operation="measurement.frames.attitude_uncertainty_propagation",
)
def propagate_through_links(
    point: FramedVector,
    links: Sequence[UncertainLink],
    *,
    joint_covariance: Sequence[Sequence[float]] | None = None,
    error_in: str = "target",
    order: int = 2,
) -> PropagatedPoint:
    """Carry a point through a chain of uncertain frame links.

    Link ``k`` maps ``p_{k-1}`` to ``p_k = G_k R_k p_{k-1} + t_k + tau_k``
    (``error_in="target"``) or ``p_k = R_k G_k p_{k-1} + t_k + tau_k``
    (``"source"``), with ``G_k = exp([theta_k]x)``. The errors ``theta_k``,
    ``tau_k`` and the error of the point have a joint centred Gaussian
    distribution: block diagonal when the links carry their own
    ``covariance`` (independent links), or the full ``6 n x 6 n`` matrix
    ``joint_covariance`` (parameters ordered link by link, each as
    ``theta_1..3, tau_1..3``) for correlated links; the covariance of the
    point is independent of the links.

    The output is expanded in the errors as a polynomial of degree three (the
    mean needs degree two, the covariance the degrees up to three against one
    and two against two) and the moments of the Gaussian errors are taken
    exactly (derived here). ``order=1`` keeps ``J S J^T`` and the nominal
    mean; ``order=2`` adds the terms of total degree four in the covariance
    and two in the mean. A chain of one link equals
    :func:`rotate_with_attitude_uncertainty_second_order` when the
    translation has no uncertainty.

    Args:
        point: Point in the source frame of the first link, with an optional
            covariance.
        links: The links, each ``target`` equal to the next ``source``.
        joint_covariance: Optional full covariance of all link parameters;
            if given, the links must not carry their own covariance.
        error_in: ``"target"`` or ``"source"``, the frame of every ``theta``.
        order: ``1`` or ``2``.

    Returns:
        The mean and covariance in the target frame of the last link with
        the first-order covariance and the nominal point for comparison.

    Raises:
        ValueError: If there are no links, the frames do not chain, the
            point is not three-dimensional, ``order`` or ``error_in`` is
            invalid, or the covariances are inconsistent or invalid.

    References:
        [EQ-MEAS-TIME-052], [EQ-MEAS-TIME-053], [REF-JCGM-100-2008].

    """
    if error_in not in ("target", "source"):
        raise ValueError("error_in must be 'target' or 'source'")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    if not links:
        raise ValueError("a chain needs at least one link")
    if len(point.values) != 3:
        raise ValueError("a three-dimensional point is required")
    if point.frame != links[0].rotation.source:
        raise ValueError(
            f"point is in frame {point.frame!r}, the first link maps from "
            f"{links[0].rotation.source!r}"
        )
    for prev, nxt in zip(links, links[1:], strict=False):
        if prev.rotation.target != nxt.rotation.source:
            raise ValueError(
                f"link to {prev.rotation.target!r} is followed by a link "
                f"from {nxt.rotation.source!r}; the chain is broken"
            )
    n = len(links)
    size = 6 * n + 3
    cov = [[0.0] * size for _ in range(size)]
    if joint_covariance is not None:
        if any(link.covariance is not None for link in links):
            raise ValueError("give a joint covariance or per-link covariances")
        joint = _checked_covariance(joint_covariance, 6 * n, "joint")
        for i in range(6 * n):
            for j in range(6 * n):
                cov[i][j] = joint[i][j]
    else:
        for k, link in enumerate(links):
            if link.covariance is None:
                continue
            for i in range(6):
                for j in range(6):
                    cov[6 * k + i][6 * k + j] = link.covariance[i][j]
    if point.covariance is not None:
        for i in range(3):
            for j in range(3):
                cov[6 * n + i][6 * n + j] = point.covariance[i][j]
    cov_t: Matrix = tuple(tuple(row) for row in cov)
    active = {i for i in range(size) if cov_t[i][i] > 0.0}
    state: list[Poly] = []
    for i in range(3):
        poly: Poly = {(): point.values[i]}
        if 6 * n + i in active:
            poly[(6 * n + i,)] = 1.0
        state.append(poly)
    for k, link in enumerate(links):
        g = _rotation_error_poly(6 * k, active)
        rot = link.rotation.matrix
        if error_in == "target":
            state = _poly_apply(g, _const_apply(rot, state))
        else:
            state = _const_apply(rot, _poly_apply(g, state))
        for i in range(3):
            state[i] = _padd(state[i], {(): link.translation[i]})
            if 6 * k + 3 + i in active:
                state[i] = _padd(state[i], {(6 * k + 3 + i,): 1.0})
    parts = [_by_degree(p) for p in state]
    nominal = tuple(p[0] for p in parts)
    first = tuple(
        tuple(
            sum(
                ca * cb * _moment2(cov_t, ia[0], ib[0])
                for ia, ca in parts[a][1].items()
                for ib, cb in parts[b][1].items()
            )
            for b in range(3)
        )
        for a in range(3)
    )
    first_sym = _sym(first)
    if order == 1:
        return PropagatedPoint(
            nominal,
            first_sym,
            first_sym,
            nominal,
            1,
            links[-1].rotation.target,
            point.unit,
        )
    mean = tuple(
        nominal[a]
        + sum(c * _moment2(cov_t, m[0], m[1]) for m, c in parts[a][2].items())
        for a in range(3)
    )
    second_rows = []
    for a in range(3):
        row = []
        for b in range(3):
            total = first[a][b]
            qa, qb = parts[a][2], parts[b][2]
            for ma, ca in qa.items():
                mean_a = _moment2(cov_t, ma[0], ma[1])
                for mb, cb in qb.items():
                    total += (
                        ca
                        * cb
                        * (
                            _moment4(cov_t, ma[0], ma[1], mb[0], mb[1])
                            - mean_a * _moment2(cov_t, mb[0], mb[1])
                        )
                    )
            for ia, ca in parts[a][1].items():
                for mb, cb in parts[b][3].items():
                    total += ca * cb * _moment4(cov_t, ia[0], mb[0], mb[1], mb[2])
            for mb, cb in parts[b][1].items():
                for ma, ca in parts[a][3].items():
                    total += ca * cb * _moment4(cov_t, mb[0], ma[0], ma[1], ma[2])
            row.append(total)
        second_rows.append(tuple(row))
    return PropagatedPoint(
        mean,
        _sym(tuple(second_rows)),
        first_sym,
        nominal,
        2,
        links[-1].rotation.target,
        point.unit,
    )
