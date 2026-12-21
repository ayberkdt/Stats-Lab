"""Second-order moments of an interpolated attitude (slerp and squad).

The attitude error of a slerp or squad attitude is a nonlinear function of the
small-angle errors of the samples. The module expands that function to degree
three in the errors, with the sample errors jointly Gaussian, and gives the
mean shift and the covariance to second order. It builds on
:mod:`uncertis.measurement.frames.attitude_interpolation` (the first-order covariance
[EQ-MEAS-TIME-081]) and :mod:`uncertis.measurement.frames.attitude_squad`, which it
does not change.

What is derived here, what is classical and not read, and what the tests check:

1. The error map and its convention. For target-frame (left) errors the true
   samples are ``exp([theta_k]x) q_k``; for source-frame (right) errors they
   are ``q_k exp([theta_k]x)``, which is the same rotation as
   ``exp([R_k theta_k]x) q_k`` exactly. The error ``phi`` of the interpolated
   attitude is defined by ``true(t) = exp([phi]x) nominal(t)`` (target) or
   ``nominal(t) exp([phi]x)`` (source), with ``phi`` the rotation vector on
   the shorter arc; ``phi_source = R(t)^T phi_target`` exactly. The convention
   is that of ``SampledAttitude.error_in``. The map is evaluated on the true
   samples with the library's own ``slerp`` in the tests.
2. The Taylor polynomial of ``phi`` to degree three in the stacked errors
   [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-111]. Derived here: the construction of
   truncated multivariate Taylor series (jets) of the quaternion exponential
   (the entire series of ``cos(|c| / 2)`` and ``sin(|c| / 2) / |c|`` in
   ``|c|^2``, expanded about the nominal value) and of the logarithm (the
   solution of ``exp(c_0 + eta) = Q`` for the jet ``eta`` by three corrections
   with the left Jacobian inverse at ``c_0``, each of which gains one degree,
   and near the identity ``2 v / w (1 - |v|^2 / (3 w^2))``). The series of the
   exponential, the angle ``2 atan(|v| / w)`` of a unit quaternion with its
   series and the Jacobian ``J_l`` are classical and not read. The
   polynomial is not written out in closed form: the tests check it against
   central finite differences of the exact error map (all second derivatives
   for slerp and a fixed subset of them for squad, third derivatives along
   random directions, both error frames), against its own remainder, whose
   ratio under halving the step is near 16 for a fourth-degree remainder, and
   against the first-order Jacobian of ``interpolate_attitude`` and
   ``squad_attitude`` for its degree-one part.
3. The moments [EQ-MEAS-TIME-111]. With ``phi = L + Q + C`` the parts of degree
   one, two and three in ``z ~ N(0, S)``: the mean shift is ``E[Q]``, the
   first-order covariance ``Cov(L)`` and the second-order covariance
   ``Cov(L) + Cov(Q) + Cov(L, C) + Cov(C, L)``, the same rule and the same
   Gaussian moment routine (Isserlis' theorem, classical, not read) as
   [EQ-MEAS-TIME-082] and [EQ-MEAS-TIME-083]. The neglected terms are of
   degree four in the errors for the mean and of degree six for the
   covariance. The tests check the moment routine against
   tensor Gauss-Hermite quadrature of the parts ``L``, ``Q`` and ``C`` (one
   record), the moments against a seeded Monte Carlo of the exact error map
   within a few Monte Carlo standard errors for the error scales 0.01, 0.1 and
   0.3 (slerp, target frame; also slerp in the source frame and squad at one
   scale each), and against a Gauss-Hermite quadrature of the exact error map
   at the scale 0.3, where the second-order result is closer than the
   first-order one.
4. Squad [EQ-MEAS-TIME-112]. The same jets are pushed through the control
   points, the two inner interpolations and the outer one of
   :mod:`uncertis.measurement.frames.attitude_squad` with the window of up to four
   samples. This is the same construction, checked in the same way (finite
   differences and Monte Carlo).

Domain: every rotation whose logarithm is taken must have an angle below ``pi``
(the shorter arc is a smooth function only there); the sample times are exact;
the errors are Gaussian rotation vectors, so a Monte Carlo of the exact map
agrees with the expansion only while the sample errors rarely move a relative
angle through ``pi``. The expansion is an asymptotic series in the error scale
and is not claimed for large errors; a measured range is in the tests and in
the decision record. Closeness of a relative angle to ``pi`` is not detected:
the polynomial is local and the ratio ``curvature_ratio`` stays small while
the exact covariance is far off (a relative angle of 3.0 rad with errors of
0.1 rad; a test documents it), so keep ``pi`` minus the relative angle well
above a few standard deviations of the sample errors. Mixed Gaussian and
non-Gaussian errors are not provided.

References:
    [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-111], [EQ-MEAS-TIME-112],
    [EQ-MEAS-TIME-081], [EQ-MEAS-TIME-082], [EQ-MEAS-TIME-083].

"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.measurement.frames.attitude_interpolation import (
    _MAX_DEGREE,
    Mono,
    Poly,
    SampledAttitude,
    _apply_const,
    _by_degree,
    _left_jacobian_inverse,
    _moments_to_second_order,
    _padd,
    _pscale,
    _sandwich,
    rotation_vector_of,
)
from uncertis.measurement.frames.attitude_squad import squad_attitude
from uncertis.measurement.frames.rotations import Quaternion
from uncertis.numerics.linalg import transpose

__all__ = [
    "SecondOrderAttitude",
    "interpolate_attitude_second_order",
    "squad_attitude_second_order",
]

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]
JetVector = list[Poly]
JetQuaternion = list[Poly]

_SERIES_TERMS = 40
_ANGLE_MARGIN = 1e-6
_ZERO3: Vector = (0.0, 0.0, 0.0)


# ------------------------------------------------------------ truncated series


@_equation("EQ-MEAS-TIME-110")
def _merge(a: Mono, b: Mono) -> Mono:
    """Return the sorted concatenation of two sorted index tuples.

    Args:
        a: Sorted tuple of at most three indices.
        b: Sorted tuple, with ``len(a) + len(b) <= 3``.

    Returns:
        The sorted tuple of all indices.

    References:
        [EQ-MEAS-TIME-110]. No mathematical equation is evaluated.

    """
    if not a:
        return b
    if not b:
        return a
    if len(a) == 1 and len(b) == 1:
        return a + b if a[0] <= b[0] else b + a
    if len(b) == 1:
        a, b = b, a
    v = a[0]
    x, y = b
    if v <= x:
        return (v, x, y)
    return (x, v, y) if v <= y else (x, y, v)


@_equation("EQ-MEAS-TIME-110")
def _jmul(a: Poly, b: Poly) -> Poly:
    """Return the product of two polynomials truncated at total degree three.

    Only the pairs of monomials whose degrees add up to at most three are
    visited.

    Args:
        a: First polynomial (monomials are sorted index tuples).
        b: Second polynomial.

    Returns:
        The product without the monomials of degree above three.

    References:
        [EQ-MEAS-TIME-110]. No mathematical equation is evaluated.

    """
    pa, pb = _by_degree(a), _by_degree(b)
    out: Poly = {}
    for da in range(_MAX_DEGREE + 1):
        for db in range(_MAX_DEGREE + 1 - da):
            for ma, ca in pa[da].items():
                for mb, cb in pb[db].items():
                    key = _merge(ma, mb)
                    out[key] = out.get(key, 0.0) + ca * cb
    return out


@_equation("EQ-MEAS-TIME-110")
def _drop_constant(a: Poly) -> Poly:
    """Return the polynomial without its constant term.

    Args:
        a: Polynomial.

    Returns:
        The terms of degree one to three.

    References:
        [EQ-MEAS-TIME-110]. No mathematical equation is evaluated.

    """
    return {m: c for m, c in a.items() if m}


@_equation("EQ-MEAS-TIME-110")
def _series_coefficients(sign_scale: float, odd: bool, point: float) -> list[float]:
    """Return the Taylor coefficients about ``point`` of an entire series in ``s``.

    The function is ``sum_m (-1)^m s^m / (sign_scale 4^m (2m)!)`` (even case,
    ``cos(sqrt(s) / 2)`` for ``sign_scale = 1``) or with ``(2m + 1)!`` (odd
    case, ``sin(sqrt(s) / 2) / sqrt(s)`` for ``sign_scale = 2``). The
    coefficient of ``(s - point)^k`` is ``sum_m term_m C(m, k) point^(m - k)``.

    Args:
        sign_scale: 1 or 2, the constant divisor of the series.
        odd: Use the factorial ``(2m + 1)!`` instead of ``(2m)!``.
        point: The expansion point, ``|c_0|^2``.

    Returns:
        The coefficients of ``(s - point)^k`` for ``k = 0, 1, 2, 3``.

    References:
        [EQ-MEAS-TIME-110].

    """
    out = []
    for k in range(_MAX_DEGREE + 1):
        total = 0.0
        for m in range(k, _SERIES_TERMS):
            fact = math.factorial(2 * m + 1 if odd else 2 * m)
            term = (-1.0) ** m / (sign_scale * 4.0**m * fact)
            total += term * math.comb(m, k) * point ** (m - k)
        out.append(total)
    return out


@_equation("EQ-MEAS-TIME-110")
def _quat_exp(c: Sequence[Poly]) -> JetQuaternion:
    """Return the unit quaternion of a rotation-vector jet.

    With ``s = |c|^2`` the quaternion is ``(C(s), S(s) c)`` for the entire
    series ``C(s) = cos(sqrt(s) / 2)`` and ``S(s) = sin(sqrt(s) / 2) /
    sqrt(s)``, expanded about the constant part of ``s``.

    Args:
        c: Three polynomials, the rotation vector.

    Returns:
        ``(w, x, y, z)`` as polynomials, exact to degree three.

    References:
        [EQ-MEAS-TIME-110].

    """
    s: Poly = {}
    for ci in c:
        s = _padd(s, _jmul(ci, ci))
    point = s.get((), 0.0)
    ds = _drop_constant(s)
    powers: list[Poly] = [{(): 1.0}, ds]
    powers.append(_jmul(ds, ds))
    powers.append(_jmul(powers[2], ds))
    cos_coef = _series_coefficients(1.0, False, point)
    sin_coef = _series_coefficients(2.0, True, point)
    w: Poly = {}
    f: Poly = {}
    for k in range(_MAX_DEGREE + 1):
        w = _padd(w, powers[k], cos_coef[k])
        f = _padd(f, powers[k], sin_coef[k])
    return [w] + [_jmul(f, ci) for ci in c]


@_equation("EQ-MEAS-TIME-110")
def _quat_mul(p: Sequence[Poly], q: Sequence[Poly]) -> JetQuaternion:
    """Return the Hamilton product of two quaternion jets.

    Args:
        p: Left factor ``(w, x, y, z)``.
        q: Right factor.

    Returns:
        ``p q`` truncated at degree three.

    References:
        [EQ-MEAS-TIME-110].

    """
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    w = _padd(
        _padd(_jmul(pw, qw), _jmul(px, qx), -1.0),
        _padd(_jmul(py, qy), _jmul(pz, qz)),
        -1.0,
    )
    x = _padd(
        _padd(_jmul(pw, qx), _jmul(px, qw)),
        _padd(_jmul(py, qz), _jmul(pz, qy), -1.0),
    )
    y = _padd(
        _padd(_jmul(pw, qy), _jmul(px, qz), -1.0),
        _padd(_jmul(py, qw), _jmul(pz, qx)),
    )
    z = _padd(
        _padd(_jmul(pw, qz), _jmul(px, qy)),
        _padd(_jmul(pz, qw), _jmul(py, qx), -1.0),
    )
    return [w, x, y, z]


@_equation("EQ-MEAS-TIME-110")
def _quat_conj(q: Sequence[Poly]) -> JetQuaternion:
    """Return the conjugate, the inverse of a unit quaternion jet.

    Args:
        q: Quaternion jet.

    Returns:
        ``(w, -x, -y, -z)``.

    References:
        [EQ-MEAS-TIME-110]. No mathematical equation is evaluated.

    """
    return [q[0]] + [_pscale(p, -1.0) for p in q[1:]]


@_equation("EQ-MEAS-TIME-110")
def _quat_const(q: Quaternion) -> JetQuaternion:
    """Return a numeric quaternion as constant polynomials.

    Args:
        q: Quaternion.

    Returns:
        Four constant polynomials.

    References:
        [EQ-MEAS-TIME-110]. No mathematical equation is evaluated.

    """
    return [{(): v} for v in (q.w, q.x, q.y, q.z)]


@_equation("EQ-MEAS-TIME-110")
def _quat_value(q: Sequence[Poly]) -> Quaternion:
    """Return the constant part of a quaternion jet.

    Args:
        q: Quaternion jet.

    Returns:
        The quaternion of the constant terms.

    References:
        [EQ-MEAS-TIME-110]. No mathematical equation is evaluated.

    """
    return Quaternion(*(p.get((), 0.0) for p in q))


@_equation("EQ-MEAS-TIME-110")
def _small_log(r: Sequence[Poly]) -> JetVector:
    """Return the rotation vector of a quaternion jet whose constant is 1.

    For ``r = (w, v)`` with ``w = 1 + e``, ``e`` of degree two or more, the
    angle is ``2 atan(|v| / w)`` and the rotation vector
    ``2 v (1 - e - |v|^2 / 3)`` up to terms of degree four.

    Args:
        r: Quaternion jet with constant part ``(1, 0, 0, 0)``.

    Returns:
        Three polynomials, exact to degree three.

    References:
        [EQ-MEAS-TIME-110].

    """
    eps = _drop_constant(r[0])
    norm2: Poly = {}
    for v in r[1:]:
        norm2 = _padd(norm2, _jmul(v, v))
    factor = _padd(_padd({(): 1.0}, eps, -1.0), norm2, -1.0 / 3.0)
    return [_pscale(_jmul(v, factor), 2.0) for v in r[1:]]


@_equation("EQ-MEAS-TIME-081")
@_equation("EQ-MEAS-TIME-110")
def _vec_log(q: Sequence[Poly]) -> JetVector:
    """Return the rotation vector jet of a unit quaternion jet.

    The constant part is ``c_0`` (angle in ``[0, pi)``). The jet ``c_0 + eta``
    is found by three corrections: with ``E = exp(c_0 + eta)`` the small
    rotation ``Q E^-1 = exp(rho)`` gives ``eta <- eta + J_l(c_0)^-1 rho``,
    which removes the error of ``eta`` to one more degree each time (the error
    is multiplied by a quantity of degree one), so three corrections are exact
    to degree three.

    Args:
        q: Quaternion jet, unit to degree three.

    Returns:
        ``log q`` as three polynomials with constant part ``c_0``.

    Raises:
        ValueError: If the constant part is a rotation by an angle too close
            to ``pi``.

    References:
        [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-081].

    """
    jet = list(q)
    if jet[0].get((), 0.0) < 0.0:
        jet = [_pscale(p, -1.0) for p in jet]
    base = _quat_value(jet)
    if base.w < _ANGLE_MARGIN:
        raise ValueError(
            "a rotation whose logarithm is taken has an angle too close to pi"
        )
    c0 = rotation_vector_of(base)
    inverse = _left_jacobian_inverse(c0)
    eta: JetVector = [{} for _ in range(3)]
    for _ in range(_MAX_DEGREE):
        c = [_padd({(): c0[i]}, eta[i]) for i in range(3)]
        residual = _quat_mul(jet, _quat_conj(_quat_exp(c)))
        rho = _small_log(residual)
        step = _apply_const(inverse, rho)
        eta = [_padd(eta[i], step[i]) for i in range(3)]
    return [_padd({(): c0[i]}, eta[i]) for i in range(3)]


# ------------------------------------------------------------ interpolations


@_equation("EQ-MEAS-TIME-080")
@_equation("EQ-MEAS-TIME-111")
def _jet_slerp(x: Sequence[Poly], y: Sequence[Poly], fraction: float) -> JetQuaternion:
    """Return the spherical linear interpolation of two quaternion jets.

    Args:
        x: Jet at ``s = 0``.
        y: Jet at ``s = 1``.
        fraction: ``s``, a number.

    Returns:
        ``exp(s log(Y X^-1)) X``.

    References:
        [EQ-MEAS-TIME-111], [EQ-MEAS-TIME-080].

    """
    delta = _vec_log(_quat_mul(y, _quat_conj(x)))
    scaled = [_pscale(d, fraction) for d in delta]
    return _quat_mul(_quat_exp(scaled), x)


@_equation("EQ-MEAS-TIME-090")
@_equation("EQ-MEAS-TIME-112")
def _jet_control(
    before: Sequence[Poly] | None, current: Sequence[Poly], after: Sequence[Poly] | None
) -> JetQuaternion:
    """Return the jet of the inner control point of a squad sample.

    Args:
        before: Jet of the sample before, or ``None`` at the first sample.
        current: Jet of the sample.
        after: Jet of the sample after, or ``None`` at the last sample.

    Returns:
        ``current`` at an end of the record, else
        ``exp(-(log(q_prev q^-1) + log(q_next q^-1)) / 4) q``.

    References:
        [EQ-MEAS-TIME-112], [EQ-MEAS-TIME-090].

    """
    if before is None or after is None:
        return list(current)
    low = _vec_log(_quat_mul(before, _quat_conj(current)))
    up = _vec_log(_quat_mul(after, _quat_conj(current)))
    shift = [_pscale(_padd(low[i], up[i]), -0.25) for i in range(3)]
    return _quat_mul(_quat_exp(shift), current)


@_equation("EQ-MEAS-TIME-080")
def _locate(samples: SampledAttitude, time: float) -> tuple[float, int, float]:
    """Return the time, the interval index and the fraction in the interval.

    Args:
        samples: The sampled attitude.
        time: A time in the sampled interval.

    Returns:
        ``(t, index, s)``.

    Raises:
        ValueError: If the time is outside the sampled interval.

    References:
        [EQ-MEAS-TIME-080].

    """
    t = require_finite_real(time, name="time")
    times = samples.times
    if t < times[0] or t > times[-1]:
        raise ValueError("the time lies outside the sampled interval")
    idx = min(bisect_right(times, t) - 1, len(times) - 2)
    return t, idx, (t - times[idx]) / (times[idx + 1] - times[idx])


@_equation("EQ-MEAS-TIME-110")
def _sample_jets(
    samples: SampledAttitude, lo: int, hi: int
) -> dict[int, JetQuaternion]:
    """Return the jets of the true samples of a window.

    The error of sample ``k`` is ``M_k z_k`` in the target frame, with
    ``M_k = I`` for target-frame errors and ``M_k = R_k`` for source-frame
    errors (``q exp(theta) = exp(R theta) q``), and the true sample is
    ``exp(M_k z_k) q_k``.

    Args:
        samples: The sampled attitude.
        lo: Index of the first sample of the window.
        hi: Index of the last sample of the window.

    Returns:
        The jets by sample index; the variable of component ``r`` of sample
        ``k`` has the index ``3 (k - lo) + r``.

    References:
        [EQ-MEAS-TIME-110].

    """
    jets: dict[int, JetQuaternion] = {}
    for k in range(lo, hi + 1):
        quat = samples.quaternions[k]
        if samples.error_in == "target":
            block: Matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        else:
            block = quat.to_matrix()
        c: JetVector = []
        for r in range(3):
            row: Poly = {}
            for j in range(3):
                if block[r][j] != 0.0:
                    row[(3 * (k - lo) + j,)] = block[r][j]
            c.append(row)
        jets[k] = _quat_mul(_quat_exp(c), _quat_const(quat))
    return jets


@_equation("EQ-MEAS-TIME-111")
def _error_polynomials(
    result: Sequence[Poly], error_in: str
) -> tuple[Quaternion, JetVector]:
    """Return the nominal attitude and the error ``phi`` as polynomials.

    Args:
        result: Jet of the true interpolated attitude.
        error_in: ``"target"`` or ``"source"``.

    Returns:
        The nominal quaternion (the constant part of ``result``) and ``phi``
        with ``true = exp(phi) nominal`` (target) or ``nominal exp(phi)``
        (source), without constant term.

    References:
        [EQ-MEAS-TIME-111].

    """
    nominal = _quat_value(result)
    relative = _quat_mul(result, _quat_conj(_quat_const(nominal)))
    phi = [_drop_constant(p) for p in _small_log(relative)]
    if error_in == "source":
        phi = [
            _drop_constant(p) for p in _apply_const(transpose(nominal.to_matrix()), phi)
        ]
    return nominal, phi


# --------------------------------------------------------------- result object


@dataclass(frozen=True)
class SecondOrderAttitude:
    """An interpolated attitude with the Taylor expansion of its error.

    Attributes:
        time: The time of the evaluation.
        index: Index of the sample at the start of the interval.
        fraction: ``s`` in ``[0, 1]`` within the interval.
        quaternion: The nominal interpolated unit quaternion.
        first_sample: Index of the first sample of the window the attitude
            depends on.
        taylor: Three polynomials, one per component of the error ``phi``,
            in the stacked errors of the window (variable ``3 (k - first) +
            r`` is component ``r`` of sample ``k``): a dictionary from the
            sorted tuple of variable indices of a monomial to its coefficient,
            with the terms of degree one to three (no constant term).
        jacobian: The ``3 x 3 m`` matrix of the terms of degree one.
        mean: ``E[phi]`` to second order, the mean shift (zero for exact
            samples).
        covariance: Covariance of ``phi`` to second order, the terms of
            degree up to four, in the error frame of the samples.
        first_order_covariance: ``J Sigma J^T``, the first-order covariance.
        error_in: Frame of ``phi``, ``"target"`` or ``"source"``.

    References:
        [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

    """

    time: float
    index: int
    fraction: float
    quaternion: Quaternion
    first_sample: int
    taylor: tuple[Poly, Poly, Poly]
    jacobian: Matrix
    mean: Vector
    covariance: Matrix
    first_order_covariance: Matrix
    error_in: str

    @property
    @_equation("EQ-MEAS-TIME-111")
    def width(self) -> int:
        """Return the number of stacked errors of the window.

        Returns:
            ``3 m``.

        References:
            [EQ-MEAS-TIME-111]. No mathematical equation is evaluated.

        """
        return len(self.jacobian[0])

    @_equation("EQ-MEAS-TIME-110")
    def hessians(self) -> tuple[Matrix, Matrix, Matrix]:
        """Return the second derivatives of the error at zero error.

        Returns:
            One symmetric ``3 m x 3 m`` matrix per component of ``phi``. A
            monomial ``z_i z_j`` with ``i != j`` of coefficient ``c`` gives the
            entries ``H_ij = H_ji = c`` and ``c z_i^2`` gives ``H_ii = 2 c``.

        References:
            [EQ-MEAS-TIME-110].

        """
        size = self.width
        out = []
        for poly in self.taylor:
            h = [[0.0] * size for _ in range(size)]
            for mono, coef in poly.items():
                if len(mono) != 2:
                    continue
                i, j = mono
                if i == j:
                    h[i][i] = 2.0 * coef
                else:
                    h[i][j] = coef
                    h[j][i] = coef
            out.append(tuple(tuple(row) for row in h))
        return out[0], out[1], out[2]

    @_equation("EQ-MEAS-TIME-110")
    def error(self, errors: Sequence[float]) -> Vector:
        """Evaluate the degree-three Taylor polynomial of the error.

        Args:
            errors: The stacked errors of the window, ``3 m`` numbers.

        Returns:
            The three components of ``phi``.

        Raises:
            ValueError: If the number of errors is not ``3 m``.

        References:
            [EQ-MEAS-TIME-110].

        """
        if len(errors) != self.width:
            raise ValueError(f"{self.width} stacked errors are required")
        out = []
        for poly in self.taylor:
            total = 0.0
            for mono, coef in poly.items():
                term = coef
                for i in mono:
                    term *= errors[i]
                total += term
            out.append(total)
        return (out[0], out[1], out[2])

    @property
    @_equation("EQ-MEAS-TIME-111")
    def curvature_ratio(self) -> float:
        """Return the relative size of the second-order correction.

        Returns:
            The Frobenius norm of ``covariance - first_order_covariance``
            divided by that of ``first_order_covariance`` (zero if the latter
            is zero). It is of the order of the square of the error scale. It is not a
            diagnostic of range: it does not detect a relative angle of the
            samples near ``pi``, where the shorter-arc logarithm is
            discontinuous within a few standard deviations and the exact
            covariance is far from the polynomial one.

        References:
            [EQ-MEAS-TIME-111].

        """
        base = math.sqrt(sum(v * v for row in self.first_order_covariance for v in row))
        if base == 0.0:
            return 0.0
        diff = math.sqrt(
            sum(
                (a - b) ** 2
                for ra, rb in zip(
                    self.covariance, self.first_order_covariance, strict=True
                )
                for a, b in zip(ra, rb, strict=True)
            )
        )
        return diff / base


@_equation("EQ-MEAS-TIME-111")
def _assemble(
    samples: SampledAttitude,
    time: float,
    index: int,
    fraction: float,
    lo: int,
    hi: int,
    result: Sequence[Poly],
    quaternion: Quaternion,
) -> SecondOrderAttitude:
    """Return the second-order result of a window from the jet of its attitude.

    Args:
        samples: The sampled attitude.
        time: The time.
        index: Interval index.
        fraction: Fraction in the interval.
        lo: First sample of the window.
        hi: Last sample of the window.
        result: Jet of the true interpolated attitude.
        quaternion: The nominal quaternion reported.

    Returns:
        The expansion, the mean and the covariances.

    References:
        [EQ-MEAS-TIME-111].

    """
    _, phi = _error_polynomials(result, samples.error_in)
    width = 3 * (hi - lo + 1)
    jac = tuple(tuple(p.get((i,), 0.0) for i in range(width)) for p in phi)
    if samples.covariance is None:
        mean: Vector = _ZERO3
        zeros = tuple(tuple(0.0 for _ in range(3)) for _ in range(3))
        second, first = zeros, zeros
    else:
        base = 3 * lo
        window = tuple(
            tuple(samples.covariance[base + i][base + j] for j in range(width))
            for i in range(width)
        )
        mean, _, second = _moments_to_second_order(phi, window)
        first = _sandwich(jac, window)
    taylor = (phi[0], phi[1], phi[2])
    return SecondOrderAttitude(
        time,
        index,
        fraction,
        quaternion,
        lo,
        taylor,
        jac,
        mean,
        second,
        first,
        samples.error_in,
    )


@_equation("EQ-MEAS-TIME-081")
@_equation("EQ-MEAS-TIME-110")
@_equation("EQ-MEAS-TIME-111")
@_scientific_method(
    "uncertis.interpolate_attitude_second_order",
    operation="measurement.attitude.interpolation_uncertainty",
)
def interpolate_attitude_second_order(
    samples: SampledAttitude, time: float
) -> SecondOrderAttitude:
    """Return the slerp attitude at a time with second-order error moments.

    The two neighbouring samples have errors ``z = (theta_1, theta_2)`` with
    the joint covariance block of ``samples``, taken Gaussian. The error
    ``phi(z)`` of ``exp(s log(Y' X'^-1)) X'`` with ``X' = exp(theta_1) q_1``
    and ``Y' = exp(theta_2) q_2`` (target frame; ``q_k exp(theta_k)`` for the
    source frame) is expanded to degree three; its mean is ``E[Q]`` and its
    covariance ``Cov(L) + Cov(Q) + Cov(L, C) + Cov(C, L)`` for the parts
    ``L``, ``Q``, ``C`` of degree one, two, three (derived here). The
    first-order covariance equals that of
    :func:`uncertis.measurement.frames.attitude_interpolation.interpolate_attitude`.

    Args:
        samples: The sampled attitude.
        time: A time in ``[times[0], times[-1]]``; no extrapolation.

    Returns:
        The nominal quaternion, the Taylor polynomial of the error, its mean
        and its second-order covariance.

    Raises:
        ValueError: If the time is outside the sampled interval or the
            relative rotation of the two samples has an angle too close to
            ``pi``.

    References:
        [EQ-MEAS-TIME-111], [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-081].

    """
    t, idx, s = _locate(samples, time)
    jets = _sample_jets(samples, idx, idx + 1)
    result = _jet_slerp(jets[idx], jets[idx + 1], s)
    q1, q2 = samples.quaternions[idx], samples.quaternions[idx + 1]
    delta = rotation_vector_of(q2 * q1.inverse())
    nominal = Quaternion.from_rotation_vector(tuple(s * d for d in delta)) * q1
    return _assemble(samples, t, idx, s, idx, idx + 1, result, nominal)


@_equation("EQ-MEAS-TIME-092")
@_equation("EQ-MEAS-TIME-110")
@_equation("EQ-MEAS-TIME-112")
@_scientific_method(
    "uncertis.squad_attitude_second_order",
    operation="measurement.attitude.interpolation_uncertainty",
)
def squad_attitude_second_order(
    samples: SampledAttitude, time: float
) -> SecondOrderAttitude:
    """Return the squad attitude at a time with second-order error moments.

    The same expansion as :func:`interpolate_attitude_second_order` for the
    squad curve of :mod:`uncertis.measurement.frames.attitude_squad` with the window
    of up to four samples ``max(i - 1, 0) .. min(i + 2, n - 1)`` and the
    control points computed from the perturbed samples (derived here).

    Args:
        samples: The sampled attitude.
        time: A time in ``[times[0], times[-1]]``; no extrapolation.

    Returns:
        The nominal quaternion, the Taylor polynomial of the error, its mean
        and its second-order covariance.

    Raises:
        ValueError: If the time is outside the sampled interval or a rotation
            whose logarithm is taken has an angle too close to ``pi``.

    References:
        [EQ-MEAS-TIME-112], [EQ-MEAS-TIME-110], [EQ-MEAS-TIME-092].

    """
    t, idx, s = _locate(samples, time)
    count = len(samples.times)
    lo, hi = max(idx - 1, 0), min(idx + 2, count - 1)
    jets = _sample_jets(samples, lo, hi)

    def control(k: int) -> JetQuaternion:
        """Return the jet of the control point of sample ``k`` of the window.

        Args:
            k: Sample index inside the window.

        Returns:
            The jet of the control point.

        References:
            [EQ-MEAS-TIME-112].

        """
        before = jets[k - 1] if k > 0 else None
        after = jets[k + 1] if k < count - 1 else None
        return _jet_control(before, jets[k], after)

    outer = _jet_slerp(jets[idx], jets[idx + 1], s)
    inner = _jet_slerp(control(idx), control(idx + 1), s)
    result = _jet_slerp(outer, inner, 2.0 * s * (1.0 - s))
    nominal = squad_attitude(samples, time).quaternion
    return _assemble(samples, t, idx, s, lo, hi, result, nominal)
