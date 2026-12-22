"""Correlated reference errors and a quadratic term in the matrix-gain model.

Two extensions of the multichannel calibration of
:mod:`uncertis.measurement.calibration.calibration_matrix_gain` and
:mod:`uncertis.measurement.calibration.calibration_gain_eiv`.

**Reference errors with a joint covariance.** The measured reference vectors
are ``x_i = xi_i + d_i`` and the readings ``y_i = G xi_i + b + e_i`` with
``e_i ~ N(0, Sigma_e)``. The stacked error ``d = (d_1, ..., d_n)`` has an
arbitrary joint covariance ``Sigma_x`` of order ``n q``: a different block for
every standard, and non-zero blocks between standards for a shared reference
material or a common systematic error. The true vectors are eliminated
exactly; with the stacked residual ``r = y - (I kron G) x - 1 kron b`` the
profile negative log-likelihood is ``(1/2) r' S^-1 r`` with
``S = I kron Sigma_e + (I kron G) Sigma_x (I kron G)'``
[EQ-MEAS-CAL-080].

- :func:`joint_reference_covariance` assembles ``Sigma_x`` from a common
  block, one block per standard, a full joint matrix, and an optional shared
  component.
- :func:`joint_eiv_gain_fit` maximises the profile likelihood, with the
  expected and observed information of the stacked coefficients as dense
  quadratic forms [EQ-MEAS-CAL-081].
- :func:`joint_eiv_inverse_prediction` inverts a new reading with the
  covariance of these coefficients, and :func:`joint_eiv_coverage_study`
  simulates its coverage next to the fit that ignores the correlation and the
  naive fit [EQ-MEAS-CAL-082].

**A quadratic term per channel.** ``y = G x + Q(x) + b + e`` with
``Q_j(x) = sum_t c_jt x_k(t) x_l(t)`` over a stated list of index pairs
``(k, l)``, the same for all channels, and unknown coefficients ``c``. The
model is linear in ``(G, c, b)``.

- :func:`quadratic_gain_fit` is the least-squares fit with covariance
  ``Sigma_e kron (X'X)^-1`` for the augmented design ``(x, monomials, 1)``
  [EQ-MEAS-CAL-083]. With no quadratic terms it is
  :func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_fit`.
- :func:`quadratic_gain_inverse_prediction` recovers ``x`` from a new reading
  by Newton iteration on the weighted least-squares condition and returns the
  first-order covariance by the implicit-function theorem
  [EQ-MEAS-CAL-084].
- :func:`quadratic_gain_coverage_study` simulates the coverage of the joint
  region and the bias of the linear fit that omits the quadratic term
  [EQ-MEAS-CAL-085].

All formulas are derived here; no published source was read for them. The
module is standard library only and sits in layer 5.

References:
    [EQ-MEAS-CAL-080], [EQ-MEAS-CAL-081], [EQ-MEAS-CAL-082],
    [EQ-MEAS-CAL-083], [EQ-MEAS-CAL-084], [EQ-MEAS-CAL-085],
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import operator
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._dense import zeros as _zeros
from uncertis.measurement.calibration.calibration_gain_eiv import (
    eiv_gain_fit,
    eiv_gain_inverse_prediction,
)
from uncertis.measurement.calibration.calibration_matrix_gain import (
    MatrixGainFit,
    MatrixGainInverse,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
)
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    inverse_spd,
    matmul,
    matvec,
    transpose,
)

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

_MAX_ALTERNATING = 60
_MAX_NEWTON = 40
_MAX_INVERSE_ITERATIONS = 100
_FLOOR = 1e-7
_MAX_DESIGN_CONDITION = 1e10


@_equation("EQ-MEAS-CAL-080")
def _vector(values: Sequence[float], name: str) -> Vector:
    """Return a non-empty vector of finite floats.

    Args:
        values: Candidate components.
        name: Field name used in error messages.

    Returns:
        The vector as a tuple.

    Raises:
        ValueError: If the vector is empty or a value is not finite.

    References:
        [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(v, name=name) for v in values)
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


@_equation("EQ-MEAS-CAL-080")
def _matrix(values: Sequence[Sequence[float]], name: str) -> Matrix:
    """Return a rectangular matrix of finite floats.

    Args:
        values: Rows.
        name: Field name used in error messages.

    Returns:
        The matrix as nested tuples.

    Raises:
        ValueError: If the rows are empty, ragged or not finite.

    References:
        [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

    """
    rows = tuple(_vector(r, name) for r in values)
    if not rows:
        raise ValueError(f"{name} must not be empty")
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"{name} must be rectangular")
    return rows


@_equation("EQ-MEAS-CAL-080")
def _rows(values: Sequence[object], name: str) -> Matrix:
    """Return rows of finite floats; a flat sequence is a single column.

    Args:
        values: Rows (sequences) or scalars (one column).
        name: Field name used in error messages.

    Returns:
        A rectangular matrix as nested tuples.

    Raises:
        ValueError: If the rows are empty, ragged or not finite.

    References:
        [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

    """
    rows: list[Vector] = []
    for item in values:
        if isinstance(item, Sequence) and not isinstance(item, str):
            rows.append(_vector(item, name))
        else:
            rows.append((require_finite_real(item, name=name),))
    if not rows:
        raise ValueError(f"{name} must not be empty")
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"{name} must be rectangular")
    return tuple(rows)


@_equation("EQ-MEAS-CAL-080")
def _symmetric(values: Sequence[Sequence[float]], size: int, name: str) -> Matrix:
    """Return a symmetric matrix with non-negative variances of a given order.

    Args:
        values: Square matrix.
        size: Required order.
        name: Field name used in error messages.

    Returns:
        The matrix as nested tuples.

    Raises:
        ValueError: If the shape is wrong, the matrix is not symmetric or a
            variance is negative.

    References:
        [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

    """
    rows = _matrix(values, name)
    if len(rows) != size or len(rows[0]) != size:
        raise ValueError(f"{name} must be {size} by {size}")
    for i in range(size):
        if rows[i][i] < 0.0:
            raise ValueError(f"{name} must have non-negative variances")
        for j in range(i):
            scale = max(1.0, abs(rows[i][j]), abs(rows[j][i]))
            if abs(rows[i][j] - rows[j][i]) > 1e-12 * scale:
                raise ValueError(f"{name} must be symmetric")
    return rows


@_equation("EQ-MEAS-CAL-082")
def _gauss_vector(rng: random.Random, factor: Matrix) -> Vector:
    """Return ``L z`` for standard normal ``z`` and a lower factor ``L``.

    Args:
        rng: A ``random.Random`` instance.
        factor: Lower triangular square root of a covariance.

    Returns:
        A draw with covariance ``L L'``.

    References:
        [EQ-MEAS-CAL-082]. No other equation is evaluated.

    """
    z = tuple(rng.gauss(0.0, 1.0) for _ in range(len(factor)))
    return tuple(
        math.fsum(factor[i][k] * z[k] for k in range(i + 1)) for i in range(len(z))
    )


@_equation("EQ-MEAS-CAL-080")
def _freeze(rows: Sequence[Sequence[float]]) -> Matrix:
    """Return a mutable matrix as nested tuples.

    Args:
        rows: Rows.

    Returns:
        The rows as tuples.

    References:
        [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

    """
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-CAL-080")
def _psd_check(matrix: Matrix, name: str) -> None:
    """Raise unless a symmetric matrix is positive semidefinite.

    Args:
        matrix: Symmetric matrix.
        name: Field name used in the error message.

    Raises:
        ValueError: If a materially negative pivot appears.

    References:
        [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

    """
    try:
        cholesky_semidefinite(matrix)
    except ValueError as exc:
        raise ValueError(f"{name} must be positive semidefinite") from exc


# --------------------------------------------------------------------------
# Joint covariance of the reference errors
# --------------------------------------------------------------------------


@_equation("EQ-MEAS-CAL-080")
@_scientific_method(
    "uncertis.joint_reference_covariance",
    operation="measurement.calibration.reference_covariance_assembly",
)
def joint_reference_covariance(
    spec: object,
    n: int,
    q: int,
    *,
    shared: Sequence[Sequence[float]] | None = None,
) -> Matrix:
    """Return the joint covariance of the stacked reference errors.

    The result has order ``n q``; the block ``(i, k)`` is the covariance
    between the errors of standard ``i`` and of standard ``k``
    [EQ-MEAS-CAL-080].

    Args:
        spec: A number (``q = 1``, the same variance for every standard), a
            sequence of ``n`` numbers (``q = 1``, one variance each), one
            ``q`` by ``q`` matrix (common to all standards, uncorrelated), a
            sequence of ``n`` such matrices (one per standard, uncorrelated)
            or a full ``n q`` by ``n q`` matrix.
        n: Number of standards.
        q: Number of quantities.
        shared: Optional ``q`` by ``q`` covariance of an error common to all
            standards, added to every block ``(i, k)`` (a shared reference
            material or a common systematic error).

    Returns:
        The symmetric positive-semidefinite joint matrix.

    Raises:
        ValueError: If the shape matches none of the forms, the matrix is
            not symmetric or not positive semidefinite.

    References:
        [EQ-MEAS-CAL-080].

    """
    size = n * q
    out = _zeros(size, size)
    if isinstance(spec, bool):
        raise ValueError("reference_covariance must be numeric")
    if isinstance(spec, int | float):
        if q != 1:
            raise ValueError("a scalar reference_covariance needs one quantity")
        v = require_finite_real(spec, name="reference_covariance")
        blocks: tuple[Matrix, ...] = (((v,),),) * n
    elif not isinstance(spec, Sequence) or not spec:
        raise ValueError("reference_covariance must not be empty")
    elif isinstance(spec[0], int | float):
        if q != 1 or len(spec) != n:
            raise ValueError("a flat reference_covariance needs q = 1 and n values")
        blocks = tuple(
            ((require_finite_real(v, name="reference_covariance"),),) for v in spec
        )
    elif (
        isinstance(spec[0], Sequence)
        and spec[0]
        and isinstance(spec[0][0], int | float)
    ):
        rows = _matrix(spec, "reference_covariance")
        if len(rows) == q and len(rows[0]) == q:
            blocks = (_symmetric(rows, q, "reference_covariance"),) * n
        elif len(rows) == size and len(rows[0]) == size:
            blocks = ()
            out = [list(r) for r in _symmetric(rows, size, "reference_covariance")]
        else:
            raise ValueError("reference_covariance has an invalid shape")
    else:
        if len(spec) != n:
            raise ValueError("one reference covariance per standard is required")
        blocks = tuple(_symmetric(m, q, "reference_covariance") for m in spec)
    for i, blk in enumerate(blocks):
        for a in range(q):
            for b in range(q):
                out[i * q + a][i * q + b] = blk[a][b]
    if shared is not None:
        sh = _symmetric(shared, q, "shared")
        for i in range(n):
            for k in range(n):
                for a in range(q):
                    for b in range(q):
                        out[i * q + a][k * q + b] += sh[a][b]
    joint = _freeze(out)
    _psd_check(joint, "reference_covariance")
    return joint


# --------------------------------------------------------------------------
# Profile likelihood of the joint model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Joint:
    """Quantities of the whole record at given coefficients.

    Attributes:
        weighted: ``w = S^-1 r`` for the stacked residual, length ``n p``.
        adjusted: ``xi_hat = x + Sigma_x A' w`` as ``n`` rows of ``q``.
        precision: ``S^-1``, order ``n p``.
        residual: ``r = y - A x - 1 kron b``, length ``n p``.
        a_sigma: ``A Sigma_x``, ``n p`` by ``n q``.

    References:
        [EQ-MEAS-CAL-080].

    """

    weighted: Vector
    adjusted: Matrix
    precision: Matrix
    residual: Vector
    a_sigma: Matrix


@_equation("EQ-MEAS-CAL-080")
def _joint_terms(
    gain: Matrix,
    offset: Vector,
    xs: Matrix,
    ys: Matrix,
    sx: Matrix,
    se: Matrix,
) -> _Joint:
    """Return the stacked terms of the profile likelihood.

    ``A = I kron G``, ``S = I kron Se + A Sx A'``, ``r = y - A x - 1 kron b``,
    ``w = S^-1 r`` and ``xi_hat = x + Sx A' w`` [EQ-MEAS-CAL-080].

    Args:
        gain: Gain matrix ``G``.
        offset: Offsets ``b``.
        xs: Measured reference vectors.
        ys: Readings.
        sx: Joint covariance of the reference errors.
        se: Covariance of the reading errors.

    Returns:
        The stacked quantities.

    Raises:
        ValueError: If ``S`` is not positive definite.

    References:
        [EQ-MEAS-CAL-080].

    """
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    a_sx = tuple(row for i in range(n) for row in matmul(gain, sx[i * q : (i + 1) * q]))
    a_t = _zeros(n * q, n * p)
    for i in range(n):
        for a in range(p):
            for k in range(q):
                a_t[i * q + k][i * p + a] = gain[a][k]
    s = [list(r) for r in matmul(a_sx, _freeze(a_t))]
    for i in range(n):
        for a in range(p):
            for b in range(p):
                s[i * p + a][i * p + b] += se[a][b]
    resid: list[float] = []
    for x, y in zip(xs, ys, strict=True):
        gx = matvec(gain, x)
        resid.extend(y[a] - gx[a] - offset[a] for a in range(p))
    r = tuple(resid)
    s_inv = inverse_spd(_freeze(s))
    w = matvec(s_inv, r)
    back = matvec(transpose(a_sx), w)
    adjusted = tuple(
        tuple(xs[i][k] + back[i * q + k] for k in range(q)) for i in range(n)
    )
    return _Joint(w, adjusted, s_inv, r, a_sx)


@_equation("EQ-MEAS-CAL-080")
def _objective(term: _Joint) -> float:
    """Return ``(1/2) r' S^-1 r``, the profile negative log-likelihood.

    Args:
        term: Stacked quantities.

    Returns:
        The objective without constants.

    References:
        [EQ-MEAS-CAL-080].

    """
    return 0.5 * math.fsum(
        r * w for r, w in zip(term.residual, term.weighted, strict=True)
    )


@_equation("EQ-MEAS-CAL-081")
def _gradient(term: _Joint, p: int, q: int) -> Vector:
    """Return the gradient of the profile negative log-likelihood.

    Entry ``(j, k)`` is ``-sum_i w_ij xi_ik`` and the offset entry of channel
    ``j`` is ``-sum_i w_ij`` [EQ-MEAS-CAL-081].

    Args:
        term: Stacked quantities.
        p: Number of channels.
        q: Number of quantities.

    Returns:
        The stacked gradient, channel by channel.

    References:
        [EQ-MEAS-CAL-081].

    """
    n = len(term.adjusted)
    out: list[float] = []
    for j in range(p):
        for k in range(q):
            out.append(
                -math.fsum(
                    term.weighted[i * p + j] * term.adjusted[i][k] for i in range(n)
                )
            )
        out.append(-math.fsum(term.weighted[i * p + j] for i in range(n)))
    return tuple(out)


@_equation("EQ-MEAS-CAL-081")
def _design_z(term: _Joint, p: int, q: int) -> Matrix:
    """Return ``Z``, the derivative of the stacked mean in the coefficients.

    ``Z[(i, a), (j, k)] = [a = j] (xi_hat_i, 1)_k`` for the stacked
    coefficients ordered channel by channel [EQ-MEAS-CAL-081].

    Args:
        term: Stacked quantities.
        p: Number of channels.
        q: Number of quantities.

    Returns:
        The ``n p`` by ``p (q + 1)`` matrix.

    References:
        [EQ-MEAS-CAL-081].

    """
    n, w = len(term.adjusted), q + 1
    z = _zeros(n * p, p * w)
    for i in range(n):
        xt = (*term.adjusted[i], 1.0)
        for a in range(p):
            for k in range(w):
                z[i * p + a][a * w + k] = xt[k]
    return _freeze(z)


@_equation("EQ-MEAS-CAL-081")
def _expected_information(term: _Joint, p: int, q: int) -> Matrix:
    """Return ``Z' S^-1 Z``, the expected information.

    The Schur complement over the true vectors of the Gauss-Newton matrix of
    the joint likelihood, evaluated with the adjusted vectors
    [EQ-MEAS-CAL-081].

    Args:
        term: Stacked quantities.
        p: Number of channels.
        q: Number of quantities.

    Returns:
        The information of the stacked coefficients.

    References:
        [EQ-MEAS-CAL-081].

    """
    z = _design_z(term, p, q)
    zt = transpose(z)
    info = matmul(zt, matmul(term.precision, z))
    return _freeze(
        [
            [0.5 * (info[i][j] + info[j][i]) for j in range(len(info))]
            for i in range(len(info))
        ]
    )


@_equation("EQ-MEAS-CAL-081")
def _observed_information(
    gain: Matrix,
    term: _Joint,
    sx: Matrix,
    se_inv: Matrix,
) -> Matrix:
    """Return the Hessian of the profile negative log-likelihood.

    With ``xt = (xi_hat, 1)``, ``M = G' Se^-1``,
    ``D[(i, l), (j, k)] = M[l][j] xt_ik - w_ij [k = l]`` and
    ``V = Sx - Sx A' S^-1 A Sx`` the Hessian is
    ``sum_i Se^-1 kron xt xt' - D' V D`` [EQ-MEAS-CAL-081].

    Args:
        gain: Gain matrix ``G``.
        term: Stacked quantities at ``G``.
        sx: Joint covariance of the reference errors.
        se_inv: ``Se^-1``.

    Returns:
        The observed information of the stacked coefficients.

    References:
        [EQ-MEAS-CAL-081].

    """
    p, q = len(gain), len(gain[0])
    n, w = len(term.adjusted), q + 1
    m = p * w
    mm = matmul(transpose(gain), se_inv)
    base = _zeros(m, m)
    d = _zeros(n * q, m)
    for i in range(n):
        xt = (*term.adjusted[i], 1.0)
        for j in range(p):
            for k in range(w):
                for j2 in range(p):
                    for k2 in range(w):
                        base[j * w + k][j2 * w + k2] += se_inv[j][j2] * xt[k] * xt[k2]
        for level in range(q):
            for j in range(p):
                for k in range(w):
                    val = mm[level][j] * xt[k]
                    if k == level:
                        val -= term.weighted[i * p + j]
                    d[i * q + level][j * w + k] = val
    asx = term.a_sigma
    inner = matmul(transpose(asx), matmul(term.precision, asx))
    v = _freeze([[sx[a][b] - inner[a][b] for b in range(n * q)] for a in range(n * q)])
    dm = _freeze(d)
    corr = matmul(transpose(dm), matmul(v, dm))
    return _freeze(
        [
            [
                0.5 * (base[i][j] - corr[i][j] + base[j][i] - corr[j][i])
                for j in range(m)
            ]
            for i in range(m)
        ]
    )


@_equation("EQ-MEAS-CAL-081")
def _flatten(gain: Matrix, offset: Vector) -> Vector:
    """Return the stacked coefficients channel by channel.

    Args:
        gain: The ``p`` by ``q`` gain matrix.
        offset: The offsets.

    Returns:
        ``(G[0], b[0], G[1], b[1], ...)``.

    References:
        [EQ-MEAS-CAL-081]. No mathematical equation is evaluated.

    """
    out: list[float] = []
    for row, b in zip(gain, offset, strict=True):
        out.extend(row)
        out.append(b)
    return tuple(out)


@_equation("EQ-MEAS-CAL-081")
def _unflatten(theta: Sequence[float], p: int, q: int) -> tuple[Matrix, Vector]:
    """Return the gain matrix and the offsets of stacked coefficients.

    Args:
        theta: Stacked coefficients.
        p: Number of channels.
        q: Number of quantities.

    Returns:
        The gain and the offsets.

    References:
        [EQ-MEAS-CAL-081]. No mathematical equation is evaluated.

    """
    w = q + 1
    gain = tuple(tuple(theta[j * w + k] for k in range(q)) for j in range(p))
    return gain, tuple(theta[j * w + q] for j in range(p))


@_equation("EQ-MEAS-CAL-080")
def _prepare(
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> tuple[Matrix, Matrix, Matrix, Matrix, Matrix]:
    """Validate the data and the covariances.

    Args:
        x: Measured reference vectors.
        y: Readings.
        reference_covariance: Covariance specification of the references.
        error_covariance: Covariance of the reading errors.

    Returns:
        The reference matrix, the readings, the joint reference covariance,
        ``Sigma_e`` and ``Sigma_e^-1``.

    Raises:
        ValueError: If the shapes disagree or ``Sigma_e`` is not positive
            definite.

    References:
        [EQ-MEAS-CAL-080]. No other equation is evaluated.

    """
    xs, ys = _rows(x, "x"), _rows(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same number of standards")
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    sx = joint_reference_covariance(reference_covariance, n, q)
    se = _symmetric(error_covariance, p, "error_covariance")
    try:
        se_inv = inverse_spd(se)
    except ValueError as exc:
        raise ValueError("error_covariance must be positive definite") from exc
    return xs, ys, sx, se, se_inv


@_equation("EQ-MEAS-CAL-080")
def _coefficients(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    xs: Matrix,
    ys: Matrix,
) -> tuple[Matrix, Vector]:
    """Validate stated coefficients against the shape of the data.

    Args:
        gain: Gain matrix.
        offset: Offsets.
        xs: Measured reference vectors.
        ys: Readings.

    Returns:
        The gain and the offsets as tuples.

    Raises:
        ValueError: If the shapes disagree.

    References:
        [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

    """
    g = _matrix(gain, "gain")
    b = _vector(offset, "offset")
    if len(g) != len(ys[0]) or len(g[0]) != len(xs[0]) or len(b) != len(g):
        raise ValueError("gain and offset disagree with the data in shape")
    return g, b


@_equation("EQ-MEAS-CAL-080")
@_scientific_method(
    "uncertis.joint_eiv_negative_log_likelihood",
    operation="measurement.calibration.negative_log_likelihood",
)
def joint_eiv_negative_log_likelihood(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> float:
    """Return the profile negative log-likelihood at given coefficients.

    ``(1/2) r' S^-1 r`` with the stacked residual ``r`` and
    ``S = I kron Se + A Sx A'``, the joint likelihood of the coefficients and
    the true vectors minimised over the true vectors, constants omitted
    [EQ-MEAS-CAL-080].

    Args:
        gain: Gain matrix.
        offset: Offsets.
        x: Measured reference vectors.
        y: Readings.
        reference_covariance: Any specification of
            :func:`joint_reference_covariance`.
        error_covariance: Positive-definite covariance of the reading errors.

    Returns:
        The objective.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-080].

    """
    xs, ys, sx, se, _ = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    return _objective(_joint_terms(g, b, xs, ys, sx, se))


@_equation("EQ-MEAS-CAL-081")
@_scientific_method(
    "uncertis.joint_eiv_gradient",
    operation="measurement.calibration.likelihood_gradient",
)
def joint_eiv_gradient(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> Vector:
    """Return the gradient of the profile negative log-likelihood.

    Entry ``(j, k)`` is ``-sum_i w_ij xi_ik`` with ``w = S^-1 r`` and
    ``xi = x + Sx A' w``; the offset entry is ``-sum_i w_ij``
    [EQ-MEAS-CAL-081].

    Args:
        gain: Gain matrix.
        offset: Offsets.
        x: Measured reference vectors.
        y: Readings.
        reference_covariance: Reference covariance specification.
        error_covariance: Positive-definite covariance of the reading errors.

    Returns:
        The stacked gradient, channel by channel.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-081].

    """
    xs, ys, sx, se, _ = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    return _gradient(_joint_terms(g, b, xs, ys, sx, se), len(g), len(g[0]))


@_equation("EQ-MEAS-CAL-081")
@_scientific_method(
    "uncertis.joint_eiv_observed_information",
    operation="measurement.calibration.observed_information",
)
def joint_eiv_observed_information(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> Matrix:
    """Return the Hessian of the profile negative log-likelihood.

    The Schur complement of the joint Hessian in the true reference vectors,
    in closed form with the dense joint covariance [EQ-MEAS-CAL-081].

    Args:
        gain: Gain matrix.
        offset: Offsets.
        x: Measured reference vectors.
        y: Readings.
        reference_covariance: Reference covariance specification.
        error_covariance: Positive-definite covariance of the reading errors.

    Returns:
        The observed information of the stacked coefficients.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-081].

    """
    xs, ys, sx, se, se_inv = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    return _observed_information(g, _joint_terms(g, b, xs, ys, sx, se), sx, se_inv)


@_equation("EQ-MEAS-CAL-081")
def joint_eiv_expected_information(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> Matrix:
    """Return the expected information at given coefficients.

    ``Z' S^-1 Z`` with the adjusted true vectors at the stated coefficients
    [EQ-MEAS-CAL-081].

    Args:
        gain: Gain matrix.
        offset: Offsets.
        x: Measured reference vectors.
        y: Readings.
        reference_covariance: Reference covariance specification.
        error_covariance: Positive-definite covariance of the reading errors.

    Returns:
        The expected information of the stacked coefficients.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-081].

    """
    xs, ys, sx, se, _ = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    return _expected_information(_joint_terms(g, b, xs, ys, sx, se), len(g), len(g[0]))


@dataclass(frozen=True)
class JointEivGainFit:
    """Errors-in-variables gain fit with jointly correlated reference errors.

    The stacked coefficient vector orders the channels one after the other,
    each as its ``q`` gains followed by its offset, as in
    :class:`~uncertis.measurement.calibration.calibration_matrix_gain.MatrixGainFit`.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        offset: The offsets ``b``.
        true_x: The adjusted true reference vectors ``xi_hat``.
        covariance: Inverse of the expected information.
        expected_information: ``Z' S^-1 Z``.
        observed_information: Hessian of the profile negative log-likelihood
            at the estimate.
        error_covariance: The stated ``Sigma_e``.
        reference_covariance: The joint covariance ``Sigma_x`` of order
            ``n q``.
        negative_log_likelihood: ``(1/2) r' S^-1 r`` at the estimate.
        step_size: Largest scaled change of the coefficients in the last
            Newton step.
        alternating_iterations: Alternating minimisations performed.
        newton_iterations: Newton steps performed.
        converged: Whether the last Newton step was below the tolerance.
        n: Number of standards.

    References:
        [EQ-MEAS-CAL-080], [EQ-MEAS-CAL-081].

    """

    gain: Matrix
    offset: Vector
    true_x: Matrix
    covariance: Matrix
    expected_information: Matrix
    observed_information: Matrix
    error_covariance: Matrix
    reference_covariance: Matrix
    negative_log_likelihood: float
    step_size: float
    alternating_iterations: int
    newton_iterations: int
    converged: bool
    n: int

    @property
    @_equation("EQ-MEAS-CAL-080")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-080")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-080]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @property
    @_equation("EQ-MEAS-CAL-081")
    def observed_covariance(self) -> Matrix:
        """Return the inverse of the observed information.

        Raises:
            ValueError: If the observed information is not positive definite.

        References:
            [EQ-MEAS-CAL-081].

        """
        return inverse_spd(self.observed_information)

    @_equation("EQ-MEAS-CAL-080")
    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + b`` for a true reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-080].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        gx = matvec(self.gain, xs)
        return tuple(g + b for g, b in zip(gx, self.offset, strict=True))

    @_equation("EQ-MEAS-CAL-082")
    def as_matrix_gain_fit(self) -> MatrixGainFit:
        """Return the fit as a :class:`MatrixGainFit` for the inverse step.

        The field ``design_inverse`` is empty because no least-squares design
        exists for these coefficients and ``dof`` is ``n - q - 1``.

        Returns:
            A fit with the stated error covariance.

        References:
            [EQ-MEAS-CAL-082].

        """
        return MatrixGainFit(
            gain=self.gain,
            offset=self.offset,
            covariance=self.covariance,
            error_covariance=self.error_covariance,
            error_known=True,
            design_inverse=(),
            n=self.n,
            dof=self.n - self.n_inputs - 1,
        )


@_equation("EQ-MEAS-CAL-081")
def _alternate(
    theta: Vector,
    p: int,
    q: int,
    xs: Matrix,
    ys: Matrix,
    sx: Matrix,
    se: Matrix,
) -> Vector:
    """Return one alternating minimisation step.

    Given the coefficients the adjusted true vectors are exact; given them the
    coefficients are the regression of every channel on ``(xi, 1)``
    [EQ-MEAS-CAL-081].

    Args:
        theta: Stacked coefficients.
        p: Number of channels.
        q: Number of quantities.
        xs: Measured reference vectors.
        ys: Readings.
        sx: Joint covariance of the reference errors.
        se: Error covariance of the readings.

    Returns:
        The updated stacked coefficients.

    Raises:
        ValueError: If the adjusted vectors do not span the design.

    References:
        [EQ-MEAS-CAL-081].

    """
    gain, offset = _unflatten(theta, p, q)
    term = _joint_terms(gain, offset, xs, ys, sx, se)
    design = tuple((*row, 1.0) for row in term.adjusted)
    dt = transpose(design)
    c_inv = inverse_spd(matmul(dt, design))
    out: list[float] = []
    for j in range(p):
        col = tuple(row[j] for row in ys)
        out.extend(matvec(c_inv, matvec(dt, col)))
    return tuple(out)


@_equation("EQ-MEAS-CAL-081")
def _solve_theta(matrix: Matrix, rhs: Vector) -> Vector:
    """Solve ``matrix z = rhs`` for a symmetric positive-definite matrix.

    Args:
        matrix: Symmetric positive-definite matrix.
        rhs: Right-hand side.

    Returns:
        The solution.

    Raises:
        ValueError: If the matrix is not positive definite.

    References:
        [EQ-MEAS-CAL-081]. No other equation is evaluated.

    """
    return matvec(inverse_spd(matrix), rhs)


@_equation("EQ-MEAS-CAL-081")
def _coefficient_scales(theta: Vector, term: _Joint, p: int, q: int) -> list[float]:
    """Return the length in which a step of every coefficient is measured.

    The length of a coefficient is the larger of its magnitude and its
    standard error from the expected information at ``term``. Both carry the
    unit of the coefficient, so a step divided by it does not depend on the
    units of the readings or of the references.

    Args:
        theta: Stacked coefficients.
        term: The joint terms at ``theta``.
        p: Number of channels.
        q: Number of quantities.

    Returns:
        One positive length per coefficient; 1 for a coefficient whose
        magnitude and standard error are both zero or not finite.

    References:
        [EQ-MEAS-CAL-081]. No new equation.

    """
    try:
        covariance = inverse_spd(_expected_information(term, p, q))
        errors = [math.sqrt(max(covariance[a][a], 0.0)) for a in range(len(theta))]
    except ValueError:
        errors = [0.0] * len(theta)
    lengths = [max(abs(v), e) for v, e in zip(theta, errors, strict=True)]
    return [s if 0.0 < s < math.inf else 1.0 for s in lengths]


@_equation("EQ-MEAS-CAL-080")
@_equation("EQ-MEAS-CAL-081")
@_scientific_method(
    "uncertis.joint_eiv_gain_fit", operation="measurement.calibration.gain_fit"
)
def joint_eiv_gain_fit(
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-12,
) -> JointEivGainFit:
    """Fit ``y = G xi + b`` when the reference errors have a joint covariance.

    The profile negative log-likelihood ``(1/2) r' S^-1 r`` of
    [EQ-MEAS-CAL-080] is minimised from the least-squares fit that ignores
    ``Sigma_x`` (with the stated ``Sigma_e``) by a few alternating exact
    minimisations followed by Newton steps with the observed information
    (Fisher scoring if it is not positive definite), each accepted only if the
    objective does not increase [EQ-MEAS-CAL-081]. A step is measured
    coefficient by coefficient in units of the larger of the coefficient's
    magnitude and its standard error, so the stopping rule does not depend
    on the units of the readings or of the references. The covariance is the
    inverse of the expected information at the estimate, the observed
    information is returned beside it.

    Args:
        x: ``n`` measured reference vectors (scalars allowed for ``q = 1``).
        y: ``n`` reading vectors (scalars allowed for ``p = 1``).
        reference_covariance: Any specification of
            :func:`joint_reference_covariance`: one block for every standard,
            or a full joint matrix with correlation between standards.
        error_covariance: Positive-definite ``p`` by ``p`` covariance of the
            reading errors.
        tolerance: Scaled Newton step at which the iteration stops.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, too few or degenerate.

    References:
        [EQ-MEAS-CAL-080], [EQ-MEAS-CAL-081].

    """
    xs, ys, sx, se, se_inv = _prepare(x, y, reference_covariance, error_covariance)
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    tol = require_finite_real(tolerance, name="tolerance")
    if tol <= 0.0:
        raise ValueError("tolerance must be positive")
    if n < q + 2:
        raise ValueError(f"at least {q + 2} standards are required")
    start = matrix_gain_fit(xs, ys, error_covariance=se)
    theta = _flatten(start.gain, start.offset)

    lengths = _coefficient_scales(
        theta, _joint_terms(start.gain, start.offset, xs, ys, sx, se), p, q
    )
    alternating = 0
    for _ in range(_MAX_ALTERNATING):
        alternating += 1
        new = _alternate(theta, p, q, xs, ys, sx, se)
        change = max(
            abs(a - b) / max(abs(a), s)
            for a, b, s in zip(new, theta, lengths, strict=True)
        )
        theta = new
        if change < 1e-3:
            break

    gain, offset = _unflatten(theta, p, q)
    term = _joint_terms(gain, offset, xs, ys, sx, se)
    objective = _objective(term)
    newton = 0
    step_size = math.inf
    for _ in range(_MAX_NEWTON):
        grad = _gradient(term, p, q)
        info = _observed_information(gain, term, sx, se_inv)
        try:
            step = _solve_theta(info, grad)
        except ValueError:
            step = _solve_theta(_expected_information(term, p, q), grad)
        step_size = max(
            abs(v) / s
            for v, s in zip(step, _coefficient_scales(theta, term, p, q), strict=True)
        )
        if step_size < tol:
            newton += 1
            theta = tuple(a - s for a, s in zip(theta, step, strict=True))
            gain, offset = _unflatten(theta, p, q)
            term = _joint_terms(gain, offset, xs, ys, sx, se)
            objective = _objective(term)
            break
        factor = 1.0
        accepted = False
        for _ in range(30):
            trial = tuple(a - factor * s for a, s in zip(theta, step, strict=True))
            tg, tb = _unflatten(trial, p, q)
            try:
                tt = _joint_terms(tg, tb, xs, ys, sx, se)
            except ValueError:
                factor *= 0.5
                continue
            value = _objective(tt)
            if value <= objective + 1e-14 * abs(objective):
                theta, gain, offset, term, objective = trial, tg, tb, tt, value
                accepted = True
                break
            factor *= 0.5
        newton += 1
        if not accepted:
            break
    expected = _expected_information(term, p, q)
    observed = _observed_information(gain, term, sx, se_inv)
    return JointEivGainFit(
        gain=gain,
        offset=offset,
        true_x=term.adjusted,
        covariance=inverse_spd(expected),
        expected_information=expected,
        observed_information=observed,
        error_covariance=se,
        reference_covariance=sx,
        negative_log_likelihood=objective,
        step_size=step_size,
        alternating_iterations=alternating,
        newton_iterations=newton,
        converged=step_size < tol,
        n=n,
    )


@_equation("EQ-MEAS-CAL-082")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (13)",
    review="locator_checked",
    relation="background",
    note=(
        "The correlated-input law is documented, but the joint errors-in-variables "
        "inverse of this gain model was not located. The locator names the GUM "
        "propagation law the code applies, read in the archived open-access copy "
        "(www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.joint_eiv_inverse_prediction",
    operation="measurement.calibration.gain_inverse_prediction",
)
def joint_eiv_inverse_prediction(
    fit: JointEivGainFit,
    y_new: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    weights: Sequence[Sequence[float]] | None = None,
) -> MatrixGainInverse:
    """Invert a calibration with correlated reference errors for a new reading.

    The estimate and the first-order covariance are those of
    :func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_inverse_prediction`
    with the covariance of the joint-model coefficients in place of the
    least-squares one [EQ-MEAS-CAL-082]. The new reading is independent of the
    calibration and its error covariance is stated, so the joint region uses
    the chi-square radius.

    Args:
        fit: The joint errors-in-variables fit.
        y_new: The new reading, ``p`` values.
        new_covariance: ``p`` by ``p`` covariance of the new reading.
        weights: Optional positive-definite weight matrix of the inversion.

    Returns:
        The estimate, its covariance and the Jacobians.

    Raises:
        ValueError: If the shapes disagree or the gain has less than full
            column rank.

    References:
        [EQ-MEAS-CAL-082], [REF-JCGM-100-2008, Section 5.2.2, Eq. (13)].

    """
    return matrix_gain_inverse_prediction(
        fit.as_matrix_gain_fit(), y_new, new_covariance, weights=weights
    )


@dataclass(frozen=True)
class JointEivCoverageStudy:
    """Seeded coverage of the inverse prediction with correlated references.

    Attributes:
        coverage: Share of replications whose region from the joint fit
            contains the true ``x``.
        ignored_coverage: The same share for the fit that keeps the block of
            every standard but ignores the correlation between standards.
        naive_coverage: The same share for the least-squares fit that ignores
            the errors in the reference vectors.
        mcse: Monte Carlo standard error of ``coverage``.
        ignored_mcse: Monte Carlo standard error of ``ignored_coverage``.
        naive_mcse: Monte Carlo standard error of ``naive_coverage``.
        level: Nominal level.
        replications: Number of replications.
        bias: Mean of ``x_hat - x_true`` for the joint fit.
        bias_mcse: Monte Carlo standard errors of ``bias``.
        mean_predicted_covariance: Mean of the first-order covariances of the
            joint fit.
        ignored_mean_predicted_covariance: The same for the fit that ignores
            the correlation.
        empirical_covariance: Sample covariance of ``x_hat - x_true`` for the
            joint fit.
        not_converged: Replications whose joint fit did not converge.

    References:
        [EQ-MEAS-CAL-082].

    """

    coverage: float
    ignored_coverage: float
    naive_coverage: float
    mcse: float
    ignored_mcse: float
    naive_mcse: float
    level: float
    replications: int
    bias: Vector
    bias_mcse: Vector
    mean_predicted_covariance: Matrix
    ignored_mean_predicted_covariance: Matrix
    empirical_covariance: Matrix
    not_converged: int


@_equation("EQ-MEAS-CAL-082")
@_scientific_method(
    "uncertis.joint_eiv_coverage_study",
    operation="measurement.calibration.gain_coverage_study",
)
def joint_eiv_coverage_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
    true_x: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    shared_covariance: Sequence[Sequence[float]] | None = None,
    level: float = 0.95,
    replications: int = 200,
    seed: int | RandomStream | None = None,
) -> JointEivCoverageStudy:
    """Simulate the inverse prediction with correlated reference errors.

    Each replication keeps the true vectors ``design`` fixed, draws the
    stacked reference errors from the joint covariance (the blocks of
    ``reference_covariance`` plus the shared component) and the readings from
    the model, fits the joint calibration, the calibration that keeps the
    block of every standard but ignores the correlation (the existing
    errors-in-variables fit) and the naive least-squares calibration, draws a
    new reading at ``true_x`` and records whether each joint region contains
    ``true_x`` [EQ-MEAS-CAL-082].

    Args:
        gain: True ``p`` by ``q`` gain matrix.
        offset: True offsets.
        design: ``n`` true reference vectors of the standards.
        reference_covariance: Any specification of
            :func:`joint_reference_covariance`.
        error_covariance: Covariance of the reading errors.
        true_x: The unknown ``x`` of the new reading.
        new_covariance: Error covariance of the new reading.
        shared_covariance: Optional ``q`` by ``q`` covariance of an error
            common to all standards.
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-082].

    """
    g = _matrix(gain, "gain")
    p, q = len(g), len(g[0])
    b = _vector(offset, "offset")
    xi = _rows(design, "design")
    n = len(xi)
    x0 = _vector(true_x, "true_x")
    if len(b) != p or len(x0) != q or len(xi[0]) != q:
        raise ValueError("gain, offset, design and true_x disagree in shape")
    sx = joint_reference_covariance(
        reference_covariance, n, q, shared=shared_covariance
    )
    se = _symmetric(error_covariance, p, "error_covariance")
    s0 = _symmetric(new_covariance, p, "new_covariance")
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    blocks = tuple(
        tuple(tuple(sx[i * q + a][i * q + c] for c in range(q)) for a in range(q))
        for i in range(n)
    )
    rng = resolve_stream(seed).child("joint-eiv-coverage").generator()
    lx, le, l0 = (cholesky_semidefinite(m) for m in (sx, se, s0))
    mean_rows = tuple(
        tuple(a + c for a, c in zip(matvec(g, row), b, strict=True)) for row in xi
    )
    mean_new = tuple(a + c for a, c in zip(matvec(g, x0), b, strict=True))
    hits = [0, 0, 0]
    bad = 0
    sums, squares = [0.0] * q, [0.0] * q
    pred = _zeros(q, q)
    pred_ignored = _zeros(q, q)
    outer = _zeros(q, q)
    for _ in range(replications):
        dx = _gauss_vector(rng, lx)
        xm = tuple(tuple(xi[i][k] + dx[i * q + k] for k in range(q)) for i in range(n))
        ys = tuple(
            tuple(m + e for m, e in zip(row, _gauss_vector(rng, le), strict=True))
            for row in mean_rows
        )
        y0 = tuple(m + e for m, e in zip(mean_new, _gauss_vector(rng, l0), strict=True))
        fit = joint_eiv_gain_fit(xm, ys, sx, se)
        if not fit.converged:
            bad += 1
        inv = joint_eiv_inverse_prediction(fit, y0, s0)
        ign = eiv_gain_inverse_prediction(eiv_gain_fit(xm, ys, blocks, se), y0, s0)
        naive = matrix_gain_inverse_prediction(
            matrix_gain_fit(xm, ys, error_covariance=se), y0, s0
        )
        for idx, est in enumerate((inv, ign, naive)):
            hits[idx] += est.contains(x0, lv)
        d0 = [a - c for a, c in zip(inv.x, x0, strict=True)]
        for i in range(q):
            sums[i] += d0[i]
            squares[i] += d0[i] * d0[i]
            for k in range(q):
                outer[i][k] += d0[i] * d0[k]
                pred[i][k] += inv.covariance[i][k]
                pred_ignored[i][k] += ign.covariance[i][k]
    r = replications
    cov = [h / r for h in hits]
    means = tuple(s / r for s in sums)
    return JointEivCoverageStudy(
        coverage=cov[0],
        ignored_coverage=cov[1],
        naive_coverage=cov[2],
        mcse=math.sqrt(cov[0] * (1.0 - cov[0]) / r),
        ignored_mcse=math.sqrt(cov[1] * (1.0 - cov[1]) / r),
        naive_mcse=math.sqrt(cov[2] * (1.0 - cov[2]) / r),
        level=lv,
        replications=r,
        bias=means,
        bias_mcse=tuple(
            math.sqrt(max(0.0, squares[i] / r - means[i] ** 2) / (r - 1))
            for i in range(q)
        ),
        mean_predicted_covariance=tuple(
            tuple(pred[i][k] / r for k in range(q)) for i in range(q)
        ),
        ignored_mean_predicted_covariance=tuple(
            tuple(pred_ignored[i][k] / r for k in range(q)) for i in range(q)
        ),
        empirical_covariance=tuple(
            tuple((outer[i][k] - sums[i] * sums[k] / r) / (r - 1) for k in range(q))
            for i in range(q)
        ),
        not_converged=bad,
    )


# --------------------------------------------------------------------------
# Quadratic term per channel
# --------------------------------------------------------------------------


@_equation("EQ-MEAS-CAL-083")
@_scientific_method(
    "uncertis.full_quadratic_terms", operation="measurement.calibration.quadratic_terms"
)
def full_quadratic_terms(q: int) -> tuple[tuple[int, int], ...]:
    """Return every product ``x_k x_l`` with ``k <= l`` for ``q`` quantities.

    Args:
        q: Number of quantities.

    Returns:
        The index pairs in lexicographic order.

    Raises:
        ValueError: If ``q`` is not a positive integer.

    References:
        [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

    """
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError("q must be a positive integer")
    return tuple((k, level) for k in range(q) for level in range(k, q))


@_equation("EQ-MEAS-CAL-083")
@_scientific_method(
    "uncertis.square_terms", operation="measurement.calibration.quadratic_terms"
)
def square_terms(q: int) -> tuple[tuple[int, int], ...]:
    """Return the squares ``x_k^2`` of ``q`` quantities (no cross products).

    Args:
        q: Number of quantities.

    Returns:
        The index pairs ``(k, k)``.

    Raises:
        ValueError: If ``q`` is not a positive integer.

    References:
        [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

    """
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError("q must be a positive integer")
    return tuple((k, k) for k in range(q))


@_equation("EQ-MEAS-CAL-083")
def _check_terms(terms: Sequence[Sequence[int]], q: int) -> tuple[tuple[int, int], ...]:
    """Validate the index pairs of the quadratic terms.

    Args:
        terms: Index pairs ``(k, l)`` with ``k <= l``.
        q: Number of quantities.

    Returns:
        The pairs as tuples.

    Raises:
        ValueError: If a pair is malformed, an index is not an integer (a
            float such as ``0.5`` or ``1.0`` is refused, not truncated), or a
            pair is out of range or repeated.

    References:
        [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

    """
    out: list[tuple[int, int]] = []
    for pair in terms:
        if len(pair) != 2:
            raise ValueError("every quadratic term is a pair of indices")
        k, level = pair
        if isinstance(k, bool) or isinstance(level, bool):
            raise ValueError("term indices must be integers")
        try:
            k, level = operator.index(k), operator.index(level)
        except TypeError as exc:
            raise ValueError("term indices must be integers") from exc
        if not 0 <= k <= level < q:
            raise ValueError("term indices must satisfy 0 <= k <= l < q")
        out.append((k, level))
    if len(set(out)) != len(out):
        raise ValueError("quadratic terms must not repeat")
    return tuple(out)


@_equation("EQ-MEAS-CAL-083")
def _features(x: Vector, terms: tuple[tuple[int, int], ...]) -> Vector:
    """Return ``(x, x_k x_l, 1)`` for the stated terms.

    Args:
        x: Reference vector.
        terms: Index pairs.

    Returns:
        The feature vector of length ``q + m + 1``.

    References:
        [EQ-MEAS-CAL-083].

    """
    return (*x, *(x[k] * x[level] for k, level in terms), 1.0)


@_equation("EQ-MEAS-CAL-084")
def _feature_gradient(x: Vector, terms: tuple[tuple[int, int], ...]) -> Matrix:
    """Return the derivative of the features with respect to ``x``.

    Row ``t`` is ``d phi_t / d x``; for ``x_k x_l`` it is
    ``[a = k] x_l + [a = l] x_k``, so a square has ``2 x_k`` [EQ-MEAS-CAL-084].

    Args:
        x: Reference vector.
        terms: Index pairs.

    Returns:
        The ``(q + m + 1)`` by ``q`` matrix.

    References:
        [EQ-MEAS-CAL-084].

    """
    q = len(x)
    rows: list[Vector] = [
        tuple(1.0 if a == k else 0.0 for a in range(q)) for k in range(q)
    ]
    for k, level in terms:
        rows.append(
            tuple(
                (x[level] if a == k else 0.0) + (x[k] if a == level else 0.0)
                for a in range(q)
            )
        )
    rows.append((0.0,) * q)
    return tuple(rows)


@dataclass(frozen=True)
class QuadraticGainFit:
    """Least-squares gain, quadratic coefficients and offset of a model.

    The model is ``y_j = sum_k G_jk x_k + sum_t c_jt x_k(t) x_l(t) + b_j``.
    The stacked coefficient vector orders the channels one after the other,
    each as its ``q`` gains, its ``m`` quadratic coefficients and its offset,
    so the entry of channel ``j`` and feature ``t`` is at ``j (q + m + 1) + t``.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        quadratic: The ``p`` by ``m`` quadratic coefficients ``c``.
        offset: The offsets ``b``.
        terms: The index pairs ``(k, l)`` of the quadratic terms.
        covariance: Covariance of the stacked coefficients,
            ``Sigma_e kron (X'X)^-1``.
        error_covariance: ``Sigma_e``, stated or estimated from the residuals.
        error_known: Whether ``Sigma_e`` was stated.
        design_inverse: ``(X'X)^-1`` for the augmented design.
        n: Number of reference standards.
        dof: ``n - q - m - 1``.
        centre: The mid-range of every reference quantity that the fit used as
            the centre of its frame, in the units of the data; empty when the
            fit was not built by :func:`quadratic_gain_fit`.
        centred: The same model written about the centre,
            ``y = G_c (x - m) + Q_c(x - m) + b_c``, as a fit whose coefficients,
            covariance and design inverse are those of the features of
            ``x - m`` (the fit in the reference frame scaled by the half-ranges
            only, with no transformation of the stacked covariance at zero);
            ``None`` when absent. The inverse prediction iterates and
            propagates in ``x - m``, where the coefficients and their
            covariance do not carry the size of the references.
        centred_source: The ``gain``, ``quadratic``, ``offset`` and
            ``covariance`` that :func:`quadratic_gain_fit` returned together
            with ``centred``; ``None`` when absent. The centred model stands
            for the fit only while the fit holds exactly these values, so a
            fit whose coefficients or covariance were replaced afterwards is
            handled about zero.

    References:
        [EQ-MEAS-CAL-083].

    """

    gain: Matrix
    quadratic: Matrix
    offset: Vector
    terms: tuple[tuple[int, int], ...]
    covariance: Matrix
    error_covariance: Matrix
    error_known: bool
    design_inverse: Matrix
    n: int
    dof: int
    centre: Vector = ()
    centred: QuadraticGainFit | None = None
    centred_source: tuple[Matrix, Matrix, Vector, Matrix] | None = None

    @property
    @_equation("EQ-MEAS-CAL-083")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-083")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @property
    @_equation("EQ-MEAS-CAL-083")
    def n_terms(self) -> int:
        """Return the number of quadratic terms ``m``.

        References:
            [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

        """
        return len(self.terms)

    @property
    @_equation("EQ-MEAS-CAL-083")
    def coefficients(self) -> Matrix:
        """Return the coefficients of every channel as ``(G_j, c_j, b_j)``.

        References:
            [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

        """
        return tuple(
            (*self.gain[j], *self.quadratic[j], self.offset[j])
            for j in range(self.n_channels)
        )

    @_equation("EQ-MEAS-CAL-083")
    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + Q(x) + b`` for a reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-083].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        model, xs = self._evaluated_at(xs)
        phi = _features(xs, model.terms)
        return tuple(
            math.fsum(c * f for c, f in zip(row, phi, strict=True))
            for row in model.coefficients
        )

    @_equation("EQ-MEAS-CAL-084")
    def jacobian(self, x: Sequence[float]) -> Matrix:
        """Return ``d f / d x = G + dQ/dx`` at a reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` by ``q`` matrix.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-084].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        model, xs = self._evaluated_at(xs)
        grad = _feature_gradient(xs, model.terms)
        return tuple(
            tuple(
                math.fsum(row[t] * grad[t][a] for t in range(len(row)))
                for a in range(len(xs))
            )
            for row in model.coefficients
        )

    @_equation("EQ-MEAS-CAL-083")
    def _evaluated_at(self, x: Vector) -> tuple[QuadraticGainFit, Vector]:
        """Return the model to evaluate and its argument for ``x``.

        The centred model is used while the fit holds its values: the terms of
        the model about zero are of the size of the squared references and
        cancel.

        References:
            [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

        """
        model = _centred_model(self)
        if model is self:
            return self, x
        return model, tuple(v - c for v, c in zip(x, self.centre, strict=True))

    @_equation("EQ-MEAS-CAL-083")
    def as_matrix_gain_fit(self) -> MatrixGainFit:
        """Return the fit as a :class:`MatrixGainFit` when there are no terms.

        Returns:
            The linear fit with the same coefficients and covariance.

        Raises:
            ValueError: If the model has quadratic terms.

        References:
            [EQ-MEAS-CAL-083].

        """
        if self.terms:
            raise ValueError("a model with quadratic terms is not a linear fit")
        return MatrixGainFit(
            gain=self.gain,
            offset=self.offset,
            covariance=self.covariance,
            error_covariance=self.error_covariance,
            error_known=self.error_known,
            design_inverse=self.design_inverse,
            n=self.n,
            dof=self.dof,
        )


@_equation("EQ-MEAS-CAL-083")
def _reference_frame(xs: Matrix) -> tuple[Vector, Vector]:
    """Return the centre and half-range of every reference quantity.

    The fit is computed in ``u = (x - centre) / half``, which lies in
    ``[-1, 1]`` whatever the position and span of the standards.

    Args:
        xs: Reference vectors.

    Returns:
        The mid-ranges and the half-ranges.

    Raises:
        ValueError: If a quantity takes a single value.

    References:
        [EQ-MEAS-CAL-083].

    """
    columns = tuple(zip(*xs, strict=True))
    lows = tuple(min(c) for c in columns)
    highs = tuple(max(c) for c in columns)
    half = tuple(0.5 * hi - 0.5 * lo for lo, hi in zip(lows, highs, strict=True))
    if any(h == 0.0 for h in half):
        raise ValueError("the reference vectors do not span the design")
    return tuple(0.5 * lo + 0.5 * hi for lo, hi in zip(lows, highs, strict=True)), half


@_equation("EQ-MEAS-CAL-083")
def _frame_to_reference(
    centre: Vector, half: Vector, terms: tuple[tuple[int, int], ...], q: int
) -> Matrix:
    """Return the map from features of ``u`` to features of ``x``.

    With ``u_k = a_k x_k + b_k``, ``a_k = 1 / half_k`` and
    ``b_k = -centre_k / half_k``, every feature of ``u`` is a linear
    combination of the features of ``x``: ``u_k`` of ``x_k`` and ``1``, and
    ``u_k u_l`` of ``x_k x_l``, ``x_k``, ``x_l`` and ``1``. Row ``t`` holds
    the combination for feature ``t`` of ``u``, so the coefficients in ``x``
    are ``A' theta_u`` and ``(X'X)^-1`` in ``x`` is ``A' (U'U)^-1 A``.

    Args:
        centre: Mid-range of every quantity.
        half: Half-range of every quantity.
        terms: Index pairs of the quadratic terms.
        q: Number of quantities.

    Returns:
        The ``(q + m + 1)`` square matrix ``A``.

    References:
        [EQ-MEAS-CAL-083].

    """
    width = q + len(terms) + 1
    slope = tuple(1.0 / h for h in half)
    shift = tuple(-c / h for c, h in zip(centre, half, strict=True))
    rows = [[0.0] * width for _ in range(width)]
    for k in range(q):
        rows[k][k] = slope[k]
        rows[k][width - 1] = shift[k]
    for t, (k, level) in enumerate(terms):
        row = rows[q + t]
        row[q + t] = slope[k] * slope[level]
        row[k] += slope[k] * shift[level]
        row[level] += shift[k] * slope[level]
        row[width - 1] = shift[k] * shift[level]
    rows[width - 1][width - 1] = 1.0
    return _freeze(rows)


@_equation("EQ-MEAS-CAL-083")
def _norm_one(matrix: Matrix) -> float:
    """Return the largest absolute column sum.

    Args:
        matrix: Rectangular matrix.

    Returns:
        The induced 1-norm.

    References:
        [EQ-MEAS-CAL-083]. No mathematical equation is evaluated.

    """
    return max(math.fsum(abs(row[j]) for row in matrix) for j in range(len(matrix[0])))


@_equation("EQ-MEAS-CAL-083")
def _centred_fit(
    coef_ref: Matrix,
    c_ref: Matrix,
    half: Vector,
    terms: tuple[tuple[int, int], ...],
    sigma: Matrix,
    error_covariance: Sequence[Sequence[float]] | None,
    n: int,
    dof: int,
) -> QuadraticGainFit | None:
    """Return the fit about the centre, in the features of ``x - centre``.

    The fit in the reference frame has the features ``(u, u_k u_l, 1)`` with
    ``u = (x - centre) / half``, and ``x - centre = half u``, so the feature
    ``d_k`` of ``d = x - centre`` is ``half_k u_k`` and ``d_k d_l`` is
    ``half_k half_l u_k u_l``. The coefficients are those of the frame divided
    by these factors and ``(X'X)^-1`` is the frame inverse divided by them on
    both sides; no other transformation is made, so nothing of the size of the
    centre enters.

    Args:
        coef_ref: Coefficients of every channel in the frame features.
        c_ref: ``(U'U)^-1`` of the frame features.
        half: Half-range of every quantity.
        terms: Index pairs of the quadratic terms.
        sigma: ``Sigma_e``, stated or estimated.
        error_covariance: The stated covariance or ``None``.
        n: Number of reference standards.
        dof: Degrees of freedom.

    Returns:
        The centred fit, or ``None`` when its coefficients are not
        representable.

    References:
        [EQ-MEAS-CAL-083].

    """
    q = len(half)
    factor = (
        [half[k] for k in range(q)]
        + [half[k] * half[level] for k, level in terms]
        + [1.0]
    )
    width = len(factor)
    coef = tuple(tuple(c[t] / factor[t] for t in range(width)) for c in coef_ref)
    c_inv = tuple(
        tuple(c_ref[a][b] / (factor[a] * factor[b]) for b in range(width))
        for a in range(width)
    )
    p = len(coef)
    cov = tuple(
        tuple(sigma[j][m] * c_inv[k][s] for m in range(p) for s in range(width))
        for j in range(p)
        for k in range(width)
    )
    finite = (
        all(math.isfinite(v) for c in coef for v in c)
        and all(math.isfinite(v) for row in c_inv for v in row)
        and all(math.isfinite(v) for row in cov for v in row)
    )
    if not finite:
        return None
    mq = len(terms)
    return QuadraticGainFit(
        gain=tuple(tuple(c[:q]) for c in coef),
        quadratic=tuple(tuple(c[q : q + mq]) for c in coef),
        offset=tuple(c[q + mq] for c in coef),
        terms=terms,
        covariance=cov,
        error_covariance=sigma,
        error_known=error_covariance is not None,
        design_inverse=c_inv,
        n=n,
        dof=dof,
    )


@_equation("EQ-MEAS-CAL-083")
@_scientific_method(
    "uncertis.quadratic_gain_fit", operation="measurement.calibration.gain_fit"
)
def quadratic_gain_fit(
    x: Sequence[object],
    y: Sequence[object],
    terms: Sequence[Sequence[int]],
    *,
    error_covariance: Sequence[Sequence[float]] | None = None,
) -> QuadraticGainFit:
    """Fit ``y = G x + Q(x) + b`` to reference standards by least squares.

    With the augmented design rows ``phi(x_i) = (x_i, x_k x_l, 1)`` collected
    in ``X`` the coefficients of every channel are ``(X'X)^-1 X' y_j`` and
    ``cov(vec B) = Sigma_e kron (X'X)^-1``; without a stated ``Sigma_e`` it is
    estimated by ``R'R / (n - q - m - 1)`` [EQ-MEAS-CAL-083]. The normal
    equations are formed in the centred and scaled references
    ``u = (x - mid) / half`` (``mid`` and ``half`` the mid-range and
    half-range of every quantity) with the columns of that design scaled by
    their largest entry, so the fit does not depend on where the standards
    lie; the coefficients, ``(X'X)^-1`` and the covariance are then
    transformed back exactly to the original variable (the map ``A'`` with
    ``u_k u_l`` expanded in ``x_k x_l``, ``x_k``, ``x_l`` and ``1``), and the
    residuals are taken in ``u``. The fit is refused when the scaled normal
    matrix has a condition number above ``1e10`` (a relative error of the
    coefficients of the order ``1e-6`` or worse could not be excluded); well
    conditioned designs agree with an exact rational solve to better than
    ``1e-12`` for offsets of ``1e5`` times the span. With an empty ``terms`` it is
    :func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_fit`.

    Args:
        x: ``n`` exact reference vectors of ``q`` values (scalars allowed
            for ``q = 1``).
        y: ``n`` reading vectors of ``p`` values (scalars allowed).
        terms: Index pairs ``(k, l)``, ``0 <= k <= l < q``, of the quadratic
            terms ``x_k x_l`` present in every channel (empty for none);
            see :func:`full_quadratic_terms` and :func:`square_terms`.
        error_covariance: Stated ``p`` by ``p`` covariance of the errors;
            estimated from the residuals when omitted.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, too few, the design is singular
            or ill-conditioned (condition number above ``1e10`` after
            centring and scaling), a quantity takes a single value, a term
            index is not an integer, or the coefficients are not
            representable in the units of the references.

    References:
        [EQ-MEAS-CAL-083].

    """
    xs, ys = _rows(x, "x"), _rows(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same number of standards")
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    tm = _check_terms(terms, q)
    width = q + len(tm) + 1
    need = width if error_covariance is not None else width + 1
    if n < need:
        raise ValueError(f"at least {need} reference standards are required")
    centre, half = _reference_frame(xs)
    design = tuple(
        _features(
            tuple((v - c) / h for v, c, h in zip(row, centre, half, strict=True)), tm
        )
        for row in xs
    )
    scale = tuple(max(abs(row[t]) for row in design) for t in range(width))
    if any(s == 0.0 for s in scale):
        raise ValueError("the reference vectors do not span the design")
    scaled = tuple(tuple(row[t] / scale[t] for t in range(width)) for row in design)
    st = transpose(scaled)
    gram = matmul(st, scaled)
    try:
        c_scaled = inverse_spd(gram)
    except ValueError as exc:
        raise ValueError(
            "the reference vectors do not span the design "
            "(the normal matrix is singular or ill-conditioned)"
        ) from exc
    condition = _norm_one(gram) * _norm_one(c_scaled)
    if not condition <= _MAX_DESIGN_CONDITION:
        raise ValueError(
            f"the design is ill-conditioned: the normal matrix of the centred and "
            f"scaled references has condition number {condition:.3g}, above "
            f"{_MAX_DESIGN_CONDITION:.0e}"
        )
    c_ref = tuple(
        tuple(c_scaled[a][b] / (scale[a] * scale[b]) for b in range(width))
        for a in range(width)
    )
    ycols = transpose(ys)
    coef_ref = tuple(
        tuple(
            v / s for v, s in zip(matvec(c_scaled, matvec(st, col)), scale, strict=True)
        )
        for col in ycols
    )
    fitted = tuple(matvec(design, c) for c in coef_ref)
    resid = tuple(tuple(ycols[j][i] - fitted[j][i] for i in range(n)) for j in range(p))
    back = _frame_to_reference(centre, half, tm, q)
    coef = tuple(
        tuple(
            math.fsum(c[t] * back[t][s] for t in range(width) if back[t][s] != 0.0)
            for s in range(width)
        )
        for c in coef_ref
    )
    c_inv = tuple(
        tuple(
            math.fsum(
                back[t][a] * c_ref[t][r] * back[r][b]
                for t in range(width)
                for r in range(width)
                if back[t][a] != 0.0 and back[r][b] != 0.0
            )
            for b in range(width)
        )
        for a in range(width)
    )
    if not all(math.isfinite(v) for c in coef for v in c) or not all(
        math.isfinite(v) for row in c_inv for v in row
    ):
        raise ValueError(
            "the coefficients are not representable in the units of the references"
        )
    dof = n - width
    if error_covariance is None:
        sigma = tuple(
            tuple(
                math.fsum(resid[j][i] * resid[m][i] for i in range(n)) / dof
                for m in range(p)
            )
            for j in range(p)
        )
    else:
        sigma = _symmetric(error_covariance, p, "error_covariance")
    mq = len(tm)
    centred = _centred_fit(coef_ref, c_ref, half, tm, sigma, error_covariance, n, dof)
    cov = tuple(
        tuple(sigma[j][m] * c_inv[k][s] for m in range(p) for s in range(width))
        for j in range(p)
        for k in range(width)
    )
    gain = tuple(tuple(c[:q]) for c in coef)
    quadratic = tuple(tuple(c[q : q + mq]) for c in coef)
    offset = tuple(c[q + mq] for c in coef)
    return QuadraticGainFit(
        gain=gain,
        quadratic=quadratic,
        offset=offset,
        terms=tm,
        covariance=cov,
        error_covariance=sigma,
        error_known=error_covariance is not None,
        design_inverse=c_inv,
        n=n,
        dof=dof,
        centre=centre,
        centred=centred,
        centred_source=(gain, quadratic, offset, cov),
    )


@dataclass(frozen=True)
class QuadraticGainInverse(MatrixGainInverse):
    """Inverse prediction of ``x`` with a quadratic term, by Newton iteration.

    It has the fields and methods of
    :class:`~uncertis.measurement.calibration.calibration_matrix_gain.MatrixGainInverse`;
    ``parameter_jacobian`` has ``p (q + m + 1)`` columns in the order of
    :class:`QuadraticGainFit`.

    Attributes:
        iterations: Newton iterations performed.
        step_size: Largest scaled change of ``x`` in the last iteration.
        converged: Whether the last step was below the tolerance and, for
            ``p = q``, the reading is reproduced by the estimate (see
            :func:`quadratic_gain_inverse_prediction`).
        reason: Empty when ``converged``; otherwise why the result is not an
            inverse prediction. The covariance of a result that is not
            ``converged`` is the first-order formula evaluated at the
            returned point and is not valid.

    References:
        [EQ-MEAS-CAL-084].

    """

    iterations: int
    step_size: float
    converged: bool
    reason: str = ""


@_equation("EQ-MEAS-CAL-084")
def _model_terms(
    fit: QuadraticGainFit, x: Vector
) -> tuple[Vector, Matrix, tuple[Matrix, ...]]:
    """Return the mean, its Jacobian and the Hessians of every channel.

    Args:
        fit: The calibration fit.
        x: Reference vector.

    Returns:
        ``f(x)``, ``d f / d x`` and, for every channel, ``d^2 f_j / d x d x'``.

    References:
        [EQ-MEAS-CAL-084].

    """
    q = len(x)
    phi = _features(x, fit.terms)
    grad = _feature_gradient(x, fit.terms)
    coef = fit.coefficients
    mean = tuple(
        math.fsum(c * f for c, f in zip(row, phi, strict=True)) for row in coef
    )
    jac = tuple(
        tuple(math.fsum(row[t] * grad[t][a] for t in range(len(row))) for a in range(q))
        for row in coef
    )
    hess: list[Matrix] = []
    for j in range(fit.n_channels):
        h = _zeros(q, q)
        for t, (k, level) in enumerate(fit.terms):
            c = fit.quadratic[j][t]
            h[k][level] += c
            h[level][k] += c
        hess.append(_freeze(h))
    return mean, jac, tuple(hess)


@_equation("EQ-MEAS-CAL-084")
def _centred_model(fit: QuadraticGainFit) -> QuadraticGainFit:
    """Return the model the inverse iteration runs on, in ``x - centre``.

    That is the centred part of the fit when it has one and the fit still
    holds the ``gain``, ``quadratic``, ``offset`` and ``covariance`` it was
    built with (``centred_source``), compared for equality. A fit in which
    one of them was replaced afterwards (``dataclasses.replace``) is no
    longer described by its centred part, and the fit itself, in ``x``, is
    returned.

    Args:
        fit: The calibration fit.

    Returns:
        The centred part, or the fit itself.

    References:
        [EQ-MEAS-CAL-084]. No new equation.

    """
    model, centre = fit.centred, fit.centre
    q = fit.n_inputs
    if model is None or len(centre) != q or model.terms != fit.terms:
        return fit
    if model.n_channels != fit.n_channels or model.n_inputs != q:
        return fit
    held = (fit.gain, fit.quadratic, fit.offset, fit.covariance)
    if fit.centred_source is None or held != fit.centred_source:
        return fit
    return model


@_equation("EQ-MEAS-CAL-084")
def _centre_start(
    fit: QuadraticGainFit, centre: Vector, y0: Vector, w: Matrix
) -> Vector:
    """Return the point from which the inverse iteration starts.

    With a centre ``m`` given (a vector of ``q`` values), one Gauss-Newton step
    of the model taken at ``m``, ``m + (J'WJ)^-1 J'W (y0 - f(m))``. Otherwise,
    or if ``J'WJ`` at the centre is not positive definite, the linear inverse
    of ``G`` and ``b``.

    Args:
        fit: The model to invert.
        centre: The point at which the step is taken; empty for none.
        y0: The new reading.
        w: The weight matrix.

    Returns:
        The starting reference vector.

    Raises:
        ValueError: If the gain matrix has less than full column rank.

    References:
        [EQ-MEAS-CAL-084].

    """
    if len(centre) == fit.n_inputs:
        mean, jac, _ = _model_terms(fit, centre)
        jw = matmul(transpose(jac), w)
        r = tuple(a - b for a, b in zip(y0, mean, strict=True))
        try:
            step = matvec(inverse_spd(matmul(jw, jac)), matvec(jw, r))
        except ValueError:
            pass
        else:
            return tuple(a + s for a, s in zip(centre, step, strict=True))
    gw0 = matmul(transpose(fit.gain), w)
    try:
        a0 = inverse_spd(matmul(gw0, fit.gain))
    except ValueError as exc:
        raise ValueError("the gain matrix must have full column rank") from exc
    s0 = tuple(a - b for a, b in zip(y0, fit.offset, strict=True))
    return matvec(a0, matvec(gw0, s0))


@_equation("EQ-MEAS-CAL-084")
@_source(
    "REF-JCGM-100-2008",
    where=None,
    review="pending",
    relation="background",
    note=(
        "A matching Newton inversion for the quadratic gain model was not "
        "established in the guide."
    ),
)
@_scientific_method(
    "uncertis.quadratic_gain_inverse_prediction",
    operation="measurement.calibration.gain_inverse_prediction",
)
def quadratic_gain_inverse_prediction(
    fit: QuadraticGainFit,
    y_new: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    weights: Sequence[Sequence[float]] | None = None,
    start: Sequence[float] | None = None,
    tolerance: float = 1e-11,
) -> QuadraticGainInverse:
    """Invert a quadratic calibration for a new reading by Newton iteration.

    ``x`` minimises ``(y0 - f(x))' W (y0 - f(x))`` with
    ``f(x) = G x + Q(x) + b``. With ``J = d f / d x`` and ``r = y0 - f`` the
    Newton step on the stationarity condition ``J' W r = 0`` is
    ``(J'WJ - sum_a (W r)_a H_a)^-1 J' W r`` with ``H_a`` the Hessian of
    channel ``a`` (the Gauss-Newton matrix ``J'WJ`` if the former is not
    positive definite), taken with halving until the objective does not
    increase, and counted as converged when the scaled step is below
    ``tolerance`` or has stopped shrinking below ``1e-7`` for three
    iterations (the rounding floor of an ill-conditioned problem); for
    ``p = q`` and ``W`` the identity it is Newton's method on
    ``f(x) = y0``. The scaled step is the largest ``|step_a| / s_a`` with
    ``s_a = max(|x_a|, l_a)``, where ``l_a = 1 / sqrt(n C_aa)`` is a length
    in the unit of reference ``a`` taken from the design inverse ``C`` of
    the fit (the root-mean-square part of that reference not explained by
    the other columns of the design), so the test does not depend on the
    unit of the references. For ``p = q`` a root of ``f(x) = y0`` must
    exist, so the estimate counts as converged only if the reading is
    reproduced: every ``|r_i|`` is at most ``1e-6 sqrt(Sigma_0,ii)`` plus
    the rounding allowance
    ``1e-7 sum_a |J_ia| s_a + 1e-9 max(|y0_i|, |f_i|)``. A
    stationary point of the objective with a larger residual (a reading
    outside the range of the calibration, where ``J`` vanishes) returns
    ``converged=False`` with a ``reason``; for ``p > q`` a residual is the
    expected least-squares misfit and is not tested. An explicit ``start`` is
    used as given. Without one, a fit that carries the centre ``m`` of its
    references starts from one Gauss-Newton step taken at the centre,
    ``m + (J'WJ)^-1 J'W (y0 - f(m))`` with ``J`` and ``f`` of the model at
    ``m``, which lies among the references whatever their offset (the tangent
    at ``x = 0`` points away from them when the vertex of the parabola lies
    between zero and the references); when ``J'WJ`` at the centre is not
    positive definite, and for a fit without a centre, the start is the linear
    inverse of ``G`` and ``b``. When the fit carries the model about its centre
    (every fit of :func:`quadratic_gain_fit` does) and still holds the
    coefficients and the covariance it was built with (see
    :attr:`QuadraticGainFit.centred_source`), the iteration, the step test, the
    residual test and the covariance are all formed in ``d = x - m``, with the
    coefficients and the covariance of that model, and ``m`` is added to the
    estimate at the end; the estimate is then good to the spacing of the
    doubles at ``m`` and the covariance does not depend on the offset or on
    the unit of the references. ``parameter_jacobian`` is reported with
    respect to the coefficients about zero in either case. A fit whose
    coefficients were replaced after it was built is handled about zero, as a
    fit without the centred model. By the implicit-function theorem, with
    ``A = J'WJ - sum_a (W r)_a H_a``,
    ``dx/d theta_(j, t) = A^-1 ((d phi_t / d x) (W r)_j - J'W_{.j} phi_t)``
    and ``dx/dy0 = A^-1 J'W``, and
    ``cov(x) = Jt cov(theta) Jt' + M Sigma_0 M'`` [EQ-MEAS-CAL-084]. The
    default weight is the identity for ``p = q`` and ``Sigma_0^-1`` otherwise.

    Args:
        fit: The calibration fit.
        y_new: The new reading, ``p`` values.
        new_covariance: ``p`` by ``p`` covariance of the new reading,
            independent of the calibration.
        weights: Optional symmetric positive-definite ``p`` by ``p`` weight
            matrix.
        start: Optional starting vector of ``q`` values.
        tolerance: Scaled step at which the iteration stops.

    Returns:
        The estimate, its covariance, the Jacobians and the iteration record.

    Raises:
        ValueError: If the shapes disagree, the Jacobian has less than full
            column rank, or the weights are not positive definite.

    References:
        [EQ-MEAS-CAL-084], [REF-JCGM-100-2008].

    """
    p, q, m = fit.n_channels, fit.n_inputs, fit.n_terms
    y0 = _vector(y_new, "y_new")
    if len(y0) != p:
        raise ValueError("y_new must have one value per channel")
    tol = require_finite_real(tolerance, name="tolerance")
    if tol <= 0.0:
        raise ValueError("tolerance must be positive")
    sigma0 = _symmetric(new_covariance, p, "new_covariance")
    if weights is not None:
        w = _symmetric(weights, p, "weights")
    elif p == q:
        w = tuple(tuple(1.0 if i == j else 0.0 for j in range(p)) for i in range(p))
    else:
        try:
            w = inverse_spd(sigma0)
        except ValueError as exc:
            raise ValueError(
                "new_covariance must be positive definite when p > q and no "
                "weights are given"
            ) from exc
    model = _centred_model(fit)
    centred = model is not fit
    shift = fit.centre if centred else (0.0,) * q
    if start is None:
        x = _centre_start(model, (0.0,) * q if centred else fit.centre, y0, w)
    else:
        given = _vector(start, "start")
        if len(given) != q:
            raise ValueError("start must have one value per input")
        x = given
        if centred:
            x = tuple(a - b for a, b in zip(given, shift, strict=True))

    def objective(point: Vector) -> float:
        """Return ``r' W r`` at a point.

        Args:
            point: Reference vector.

        Returns:
            The weighted squared residual.

        References:
            [EQ-MEAS-CAL-084].

        """
        mean = model.predict(point)
        r = tuple(a - b for a, b in zip(y0, mean, strict=True))
        wr = matvec(w, r)
        return math.fsum(a * b for a, b in zip(r, wr, strict=True))

    lengths = []
    for a in range(q):
        diagonal = model.design_inverse[a][a]
        lengths.append(
            1.0 / (math.sqrt(model.n) * math.sqrt(diagonal))
            if 0.0 < diagonal < math.inf
            else 0.0
        )

    def scales(point: Vector) -> list[float]:
        """Return the length ``s_a`` of each component at a point.

        Args:
            point: Reference vector.

        Returns:
            ``max(|x_a|, l_a)``, or 1 for a component in which both are zero.

        References:
            [EQ-MEAS-CAL-084]. No new equation.

        """
        out = [max(abs(v), length) for v, length in zip(point, lengths, strict=True)]
        return [s if 0.0 < s < math.inf else 1.0 for s in out]

    iterations = 0
    step_size = math.inf
    stalled = 0
    settled = False
    for _ in range(_MAX_INVERSE_ITERATIONS):
        mean, jac, hess = _model_terms(model, x)
        r = tuple(a - b for a, b in zip(y0, mean, strict=True))
        wr = matvec(w, r)
        jw = matmul(transpose(jac), w)
        score = matvec(jw, r)
        gauss = matmul(jw, jac)
        full = _freeze(
            [
                [
                    gauss[a][b] - math.fsum(wr[c] * hess[c][a][b] for c in range(p))
                    for b in range(q)
                ]
                for a in range(q)
            ]
        )
        try:
            step = matvec(inverse_spd(full), score)
        except ValueError:
            try:
                step = matvec(inverse_spd(gauss), score)
            except ValueError as exc:
                raise ValueError("the Jacobian must have full column rank") from exc
        previous, step_size = (
            step_size,
            max(abs(v) / s for v, s in zip(step, scales(x), strict=True)),
        )
        iterations += 1
        if step_size < tol:
            x = tuple(a + s for a, s in zip(x, step, strict=True))
            break
        stalled = stalled + 1 if _FLOOR > step_size > 0.5 * previous else 0
        if stalled >= 3:
            x = tuple(a + s for a, s in zip(x, step, strict=True))
            settled = True
            break
        base = objective(x)
        factor = 1.0
        moved = False
        for _ in range(40):
            trial = tuple(a + factor * s for a, s in zip(x, step, strict=True))
            if objective(trial) <= base * (1.0 + 1e-14):
                x = trial
                moved = True
                break
            factor *= 0.5
        if not moved:
            break
    mean, jac, hess = _model_terms(model, x)
    r = tuple(a - b for a, b in zip(y0, mean, strict=True))
    reason = "" if step_size < tol or settled else "the iteration did not converge"
    if not reason and p == q:
        final = scales(x)
        for i in range(p):
            allowance = (
                1e-6 * math.sqrt(max(sigma0[i][i], 0.0))
                + _FLOOR * math.fsum(abs(jac[i][a]) * final[a] for a in range(q))
                + 1e-9 * max(abs(y0[i]), abs(mean[i]))
            )
            if not abs(r[i]) <= allowance:
                reason = (
                    f"the reading is not reproduced: residual {r[i]:.6g} of channel "
                    f"{i} exceeds {allowance:.3g}, so no reference vector gives it"
                )
                break
    wr = matvec(w, r)
    jw = matmul(transpose(jac), w)
    full = _freeze(
        [
            [
                matmul(jw, jac)[a][b]
                - math.fsum(wr[c] * hess[c][a][b] for c in range(p))
                for b in range(q)
            ]
            for a in range(q)
        ]
    )
    try:
        a_inv = inverse_spd(full)
    except ValueError as exc:
        raise ValueError("the Jacobian must have full column rank") from exc
    phi = _features(x, fit.terms)
    dphi = _feature_gradient(x, fit.terms)
    width = q + m + 1
    cols: list[Vector] = []
    for j in range(p):
        for t in range(width):
            v = tuple(dphi[t][a] * wr[j] - jw[a][j] * phi[t] for a in range(q))
            cols.append(matvec(a_inv, v))
    pjac = transpose(tuple(cols))
    reading = matmul(a_inv, jw)
    cov_theta = matmul(matmul(pjac, model.covariance), transpose(pjac))
    if centred:
        phi = _features(tuple(a + b for a, b in zip(x, shift, strict=True)), fit.terms)
        dphi = _feature_gradient(
            tuple(a + b for a, b in zip(x, shift, strict=True)), fit.terms
        )
        cols = []
        for j in range(p):
            for t in range(width):
                v = tuple(dphi[t][a] * wr[j] - jw[a][j] * phi[t] for a in range(q))
                cols.append(matvec(a_inv, v))
        pjac = transpose(tuple(cols))
        x = tuple(a + b for a, b in zip(x, shift, strict=True))
    cov_y = matmul(matmul(reading, sigma0), transpose(reading))
    cov = tuple(
        tuple(
            0.5 * (cov_theta[i][k] + cov_theta[k][i] + cov_y[i][k] + cov_y[k][i])
            for k in range(q)
        )
        for i in range(q)
    )
    return QuadraticGainInverse(
        x=x,
        covariance=cov,
        parameter_jacobian=pjac,
        reading_jacobian=reading,
        residual=r,
        weights=w,
        error_known=fit.error_known,
        dof=fit.dof,
        iterations=iterations,
        step_size=step_size,
        converged=not reason,
        reason=reason,
    )


@dataclass(frozen=True)
class QuadraticGainCoverageStudy:
    """Seeded coverage of the inverse prediction with a quadratic term.

    Attributes:
        coverage: Share of replications whose region from the quadratic fit
            contains the true ``x``.
        linear_coverage: The same share for the linear fit that omits the
            quadratic term.
        mcse: Monte Carlo standard error of ``coverage``.
        linear_mcse: Monte Carlo standard error of ``linear_coverage``.
        level: Nominal level.
        replications: Number of replications.
        bias: Mean of ``x_hat - x_true`` for the quadratic fit.
        linear_bias: The same mean for the linear fit.
        bias_mcse: Monte Carlo standard errors of ``bias``.
        linear_bias_mcse: Monte Carlo standard errors of ``linear_bias``.
        mean_predicted_covariance: Mean of the first-order covariances.
        empirical_covariance: Sample covariance of ``x_hat - x_true``.
        not_converged: Replications whose Newton iteration did not converge.
        error_known: Whether the error covariance was stated in each fit.

    References:
        [EQ-MEAS-CAL-085].

    """

    coverage: float
    linear_coverage: float
    mcse: float
    linear_mcse: float
    level: float
    replications: int
    bias: Vector
    linear_bias: Vector
    bias_mcse: Vector
    linear_bias_mcse: Vector
    mean_predicted_covariance: Matrix
    empirical_covariance: Matrix
    not_converged: int
    error_known: bool


@_equation("EQ-MEAS-CAL-085")
@_scientific_method(
    "uncertis.quadratic_gain_coverage_study",
    operation="measurement.calibration.gain_coverage_study",
)
def quadratic_gain_coverage_study(
    gain: Sequence[Sequence[float]],
    quadratic: Sequence[Sequence[float]],
    offset: Sequence[float],
    terms: Sequence[Sequence[int]],
    design: Sequence[object],
    true_x: Sequence[float],
    error_covariance: Sequence[Sequence[float]],
    new_covariance: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    replications: int = 500,
    estimate_error: bool = False,
    seed: int | RandomStream | None = None,
) -> QuadraticGainCoverageStudy:
    """Simulate the inverse prediction of the quadratic-term model.

    Each replication draws readings of the reference standards ``design``
    from ``y = G x + Q(x) + b + e``, fits the quadratic calibration and the
    linear one that omits the quadratic term (``Sigma_e`` stated or, with
    ``estimate_error``, estimated), draws a new reading at ``true_x``, inverts
    both and records whether each joint region contains ``true_x``
    [EQ-MEAS-CAL-085].

    Args:
        gain: True ``p`` by ``q`` gain matrix.
        quadratic: True ``p`` by ``m`` quadratic coefficients.
        offset: True offsets.
        terms: Index pairs of the quadratic terms.
        design: ``n`` reference vectors of the calibration.
        true_x: The unknown ``x`` of the new reading.
        error_covariance: True error covariance of the calibration readings.
        new_covariance: Error covariance of the new reading.
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        estimate_error: Estimate ``Sigma_e`` in every fit instead of stating
            it.
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-085].

    """
    g = _matrix(gain, "gain")
    p, q = len(g), len(g[0])
    tm = _check_terms(terms, q)
    cq = (
        tuple(_vector(r, "quadratic") for r in quadratic)
        if tm
        else tuple(() for _ in range(p))
    )
    b = _vector(offset, "offset")
    xs = _rows(design, "design")
    x0 = _vector(true_x, "true_x")
    if len(b) != p or len(cq) != p or len(x0) != q or len(xs[0]) != q:
        raise ValueError("gain, quadratic, offset, design and true_x disagree in shape")
    if any(len(r) != len(tm) for r in cq):
        raise ValueError("quadratic must have one coefficient per term")
    sig = _symmetric(error_covariance, p, "error_covariance")
    sig0 = _symmetric(new_covariance, p, "new_covariance")
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    rng = resolve_stream(seed).child("quadratic-gain-coverage").generator()
    lf, lf0 = cholesky_semidefinite(sig), cholesky_semidefinite(sig0)
    coef = tuple((*g[j], *cq[j], b[j]) for j in range(p))

    def mean_at(point: Vector) -> Vector:
        """Return the true mean indication at a reference vector.

        Args:
            point: Reference vector.

        Returns:
            ``G x + Q(x) + b``.

        References:
            [EQ-MEAS-CAL-085].

        """
        phi = _features(point, tm)
        return tuple(
            math.fsum(c * f for c, f in zip(row, phi, strict=True)) for row in coef
        )

    mean_rows = tuple(mean_at(row) for row in xs)
    mean_new = mean_at(x0)
    hits = [0, 0]
    bad = 0
    sums = [[0.0] * q, [0.0] * q]
    squares = [[0.0] * q, [0.0] * q]
    pred = _zeros(q, q)
    outer = _zeros(q, q)
    for _ in range(replications):
        ys = tuple(
            tuple(m + e for m, e in zip(row, _gauss_vector(rng, lf), strict=True))
            for row in mean_rows
        )
        y0 = tuple(
            m + e for m, e in zip(mean_new, _gauss_vector(rng, lf0), strict=True)
        )
        stated = None if estimate_error else sig
        qfit = quadratic_gain_fit(xs, ys, tm, error_covariance=stated)
        lfit = matrix_gain_fit(xs, ys, error_covariance=stated)
        qinv = quadratic_gain_inverse_prediction(qfit, y0, sig0)
        linv = matrix_gain_inverse_prediction(lfit, y0, sig0)
        if not qinv.converged:
            bad += 1
        for idx, est in enumerate((qinv, linv)):
            hits[idx] += est.contains(x0, lv)
            for i in range(q):
                d = est.x[i] - x0[i]
                sums[idx][i] += d
                squares[idx][i] += d * d
        d0 = [a - c for a, c in zip(qinv.x, x0, strict=True)]
        for i in range(q):
            for k in range(q):
                outer[i][k] += d0[i] * d0[k]
                pred[i][k] += qinv.covariance[i][k]
    r = replications
    c1, c2 = hits[0] / r, hits[1] / r
    means = tuple(tuple(s / r for s in row) for row in sums)
    mcses = tuple(
        tuple(
            math.sqrt(max(0.0, squares[idx][i] / r - means[idx][i] ** 2) / (r - 1))
            for i in range(q)
        )
        for idx in range(2)
    )
    return QuadraticGainCoverageStudy(
        coverage=c1,
        linear_coverage=c2,
        mcse=math.sqrt(c1 * (1.0 - c1) / r),
        linear_mcse=math.sqrt(c2 * (1.0 - c2) / r),
        level=lv,
        replications=r,
        bias=means[0],
        linear_bias=means[1],
        bias_mcse=mcses[0],
        linear_bias_mcse=mcses[1],
        mean_predicted_covariance=tuple(
            tuple(pred[i][k] / r for k in range(q)) for i in range(q)
        ),
        empirical_covariance=tuple(
            tuple(
                (outer[i][k] - sums[0][i] * sums[0][k] / r) / (r - 1) for k in range(q)
            )
            for i in range(q)
        ),
        not_converged=bad,
        error_known=not estimate_error,
    )
