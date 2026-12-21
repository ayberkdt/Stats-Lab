"""Matrix-gain multichannel calibration with errors in the reference vectors.

The multichannel model of
:mod:`uncertis.measurement.calibration.calibration_matrix_gain`,
``y_i = G xi_i + b + e_i`` with ``e_i ~ N(0, Sigma_e)``, assumes that the reference
vectors of the standards are exact. Here the standards are known only through measured
vectors ``x_i = xi_i + d_i`` with independent errors ``d_i ~ N(0, Sigma_x,i)`` of known
covariance, and the true vectors ``xi_i`` are unknown parameters beside ``G`` and ``b``
(the functional model).

- :func:`eiv_gain_fit` maximises the joint likelihood of ``G``, ``b`` and the
  true vectors. Eliminating each ``xi_i`` leaves the generalised least-squares
  objective ``sum_i r_i' S_i^-1 r_i`` with ``r_i = y_i - G x_i - b`` and
  ``S_i = Sigma_e + G Sigma_x,i G'`` [EQ-MEAS-CAL-070]. It is solved by
  alternating exact minimisation followed by Newton steps with the observed
  information, and returns the adjusted true vectors and the information
  matrices of the coefficients [EQ-MEAS-CAL-071].
- :func:`eiv_gain_inverse_prediction` recovers an unknown ``x`` from a new
  reading with the covariance of the errors-in-variables coefficients, by the
  first-order propagation of
  :func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_inverse_prediction`
  [EQ-MEAS-CAL-072].
- :func:`eiv_gain_coverage_study` simulates the coverage of the joint region
  and the bias of the naive fit that ignores the errors in the reference
  vectors [EQ-MEAS-CAL-073].

With ``Sigma_x = 0`` the fit is the least-squares fit of
:func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_fit` with a
stated error covariance; for one channel and one quantity it is the York line of
:func:`~uncertis.measurement.calibration.calibration.york_line` [EQ-MEAS-CAL-073]. All
formulas are derived here; no published source was read for them. The module is standard
library only and sits in layer 5.

References:
    [EQ-MEAS-CAL-070], [EQ-MEAS-CAL-071], [EQ-MEAS-CAL-072],
    [EQ-MEAS-CAL-073], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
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

_MAX_ALTERNATING = 1500
_MAX_NEWTON = 40


@_equation("EQ-MEAS-CAL-070")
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
        [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(v, name=name) for v in values)
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


@_equation("EQ-MEAS-CAL-070")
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
        [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

    """
    rows = tuple(_vector(r, name) for r in values)
    if not rows:
        raise ValueError(f"{name} must not be empty")
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"{name} must be rectangular")
    return rows


@_equation("EQ-MEAS-CAL-070")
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
        [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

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


@_equation("EQ-MEAS-CAL-070")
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
        [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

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


@_equation("EQ-MEAS-CAL-070")
def _reference_covariances(spec: object, n: int, q: int) -> tuple[Matrix, ...]:
    """Return one ``q`` by ``q`` reference covariance for every standard.

    Args:
        spec: A number (``q = 1``, common variance), a sequence of ``n``
            numbers (``q = 1``, one variance each), one ``q`` by ``q``
            matrix (common) or a sequence of ``n`` such matrices.
        n: Number of standards.
        q: Number of quantities.

    Returns:
        The ``n`` matrices.

    Raises:
        ValueError: If the shape does not match ``n`` and ``q``.

    References:
        [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

    """
    if isinstance(spec, bool):
        raise ValueError("reference_covariance must be numeric")
    if isinstance(spec, int | float):
        if q != 1:
            raise ValueError("a scalar reference_covariance needs one quantity")
        v = require_finite_real(spec, name="reference_covariance")
        return (_symmetric(((v,),), 1, "reference_covariance"),) * n
    if not isinstance(spec, Sequence) or not spec:
        raise ValueError("reference_covariance must not be empty")
    first = spec[0]
    if isinstance(first, int | float):
        if q != 1 or len(spec) != n:
            raise ValueError("a flat reference_covariance needs q = 1 and n values")
        return tuple(_symmetric(((v,),), 1, "reference_covariance") for v in spec)
    if not isinstance(first, Sequence):
        raise ValueError("reference_covariance has an invalid shape")
    if first and isinstance(first[0], int | float):
        common = _symmetric(spec, q, "reference_covariance")
        return (common,) * n
    if len(spec) != n:
        raise ValueError("one reference covariance per standard is required")
    return tuple(_symmetric(m, q, "reference_covariance") for m in spec)


@_equation("EQ-MEAS-CAL-073")
def _gauss_vector(rng: random.Random, factor: Matrix) -> Vector:
    """Return ``L z`` for standard normal ``z`` and a lower factor ``L``.

    Args:
        rng: A ``random.Random`` instance.
        factor: Lower triangular square root of a covariance.

    Returns:
        A draw with covariance ``L L'``.

    References:
        [EQ-MEAS-CAL-073]. No other equation is evaluated.

    """
    z = tuple(rng.gauss(0.0, 1.0) for _ in range(len(factor)))
    return tuple(
        math.fsum(factor[i][k] * z[k] for k in range(i + 1)) for i in range(len(z))
    )


@_equation("EQ-MEAS-CAL-071")
def _kron(a: Matrix, b: Matrix) -> Matrix:
    """Return the Kronecker product ``a kron b``.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product, with row ``j * rows(b) + k`` for entry ``(j, k)``.

    References:
        [EQ-MEAS-CAL-071]. No other equation is evaluated.

    """
    return tuple(
        tuple(a[j][level] * b[k][s] for level in range(len(a)) for s in range(len(b)))
        for j in range(len(a))
        for k in range(len(b))
    )


@_equation("EQ-MEAS-CAL-071")
def _flatten(gain: Matrix, offset: Vector) -> Vector:
    """Return the stacked coefficients channel by channel.

    Args:
        gain: The ``p`` by ``q`` gain matrix.
        offset: The offsets.

    Returns:
        ``(G[0], b[0], G[1], b[1], ...)``.

    References:
        [EQ-MEAS-CAL-071]. No mathematical equation is evaluated.

    """
    out: list[float] = []
    for row, b in zip(gain, offset, strict=True):
        out.extend(row)
        out.append(b)
    return tuple(out)


@_equation("EQ-MEAS-CAL-071")
def _unflatten(theta: Sequence[float], p: int, q: int) -> tuple[Matrix, Vector]:
    """Return the gain matrix and the offsets of stacked coefficients.

    Args:
        theta: Stacked coefficients.
        p: Number of channels.
        q: Number of quantities.

    Returns:
        The gain and the offsets.

    References:
        [EQ-MEAS-CAL-071]. No mathematical equation is evaluated.

    """
    w = q + 1
    gain = tuple(tuple(theta[j * w + k] for k in range(q)) for j in range(p))
    return gain, tuple(theta[j * w + q] for j in range(p))


@dataclass(frozen=True)
class _Standard:
    """Quantities of one standard at given coefficients.

    Attributes:
        weighted: ``w = S^-1 r``.
        adjusted: ``xi_hat = x + Sigma_x G' w``, the maximum-likelihood true
            vector given the coefficients.
        precision: ``S^-1``.
        residual: ``r = y - G x - b``.

    References:
        [EQ-MEAS-CAL-070].

    """

    weighted: Vector
    adjusted: Vector
    precision: Matrix
    residual: Vector


@_equation("EQ-MEAS-CAL-070")
def _standards(
    gain: Matrix,
    offset: Vector,
    xs: Matrix,
    ys: Matrix,
    sx: tuple[Matrix, ...],
    se: Matrix,
) -> list[_Standard]:
    """Return the per-standard terms at given coefficients.

    ``r = y - G x - b``, ``S = Sigma_e + G Sigma_x G'``, ``w = S^-1 r`` and
    ``xi_hat = x + Sigma_x G' w`` [EQ-MEAS-CAL-070].

    Args:
        gain: Gain matrix ``G``.
        offset: Offsets ``b``.
        xs: Measured reference vectors.
        ys: Readings.
        sx: Reference covariances.
        se: Error covariance of the readings.

    Returns:
        One record per standard.

    Raises:
        ValueError: If some ``S`` is not positive definite.

    References:
        [EQ-MEAS-CAL-070].

    """
    gt = transpose(gain)
    out: list[_Standard] = []
    for x, y, c in zip(xs, ys, sx, strict=True):
        gx = matvec(gain, x)
        r = tuple(y[a] - gx[a] - offset[a] for a in range(len(y)))
        gcg = matmul(matmul(gain, c), gt)
        s = tuple(
            tuple(se[a][b] + gcg[a][b] for b in range(len(se))) for a in range(len(se))
        )
        s_inv = inverse_spd(s)
        w = matvec(s_inv, r)
        cgw = matvec(c, matvec(gt, w))
        xi = tuple(x[k] + cgw[k] for k in range(len(x)))
        out.append(_Standard(w, xi, s_inv, r))
    return out


@_equation("EQ-MEAS-CAL-070")
def _objective(terms: Sequence[_Standard]) -> float:
    """Return ``(1/2) sum r' S^-1 r``, the negative log-likelihood.

    Args:
        terms: Per-standard terms.

    Returns:
        The profile negative log-likelihood without constants.

    References:
        [EQ-MEAS-CAL-070].

    """
    return 0.5 * math.fsum(
        math.fsum(r * w for r, w in zip(t.residual, t.weighted, strict=True))
        for t in terms
    )


@_equation("EQ-MEAS-CAL-071")
def _gradient(terms: Sequence[_Standard]) -> Vector:
    """Return the gradient of the profile negative log-likelihood.

    Entry ``(j, k)`` is ``-sum_i w_ij xi_ik`` and the offset entry of channel
    ``j`` is ``-sum_i w_ij`` [EQ-MEAS-CAL-071].

    Args:
        terms: Per-standard terms.

    Returns:
        The stacked gradient.

    References:
        [EQ-MEAS-CAL-071].

    """
    p = len(terms[0].weighted)
    q = len(terms[0].adjusted)
    out: list[float] = []
    for j in range(p):
        for k in range(q):
            out.append(-math.fsum(t.weighted[j] * t.adjusted[k] for t in terms))
        out.append(-math.fsum(t.weighted[j] for t in terms))
    return tuple(out)


@_equation("EQ-MEAS-CAL-071")
def _expected_information(terms: Sequence[_Standard]) -> Matrix:
    """Return ``sum_i S_i^-1 kron (xi_i, 1)(xi_i, 1)'``.

    Args:
        terms: Per-standard terms.

    Returns:
        The expected (Fisher) information of the stacked coefficients.

    References:
        [EQ-MEAS-CAL-071].

    """
    p = len(terms[0].weighted)
    w = len(terms[0].adjusted) + 1
    m = p * w
    acc = [[0.0] * m for _ in range(m)]
    for t in terms:
        xt = (*t.adjusted, 1.0)
        outer = tuple(tuple(a * b for b in xt) for a in xt)
        block = _kron(t.precision, outer)
        for i in range(m):
            for j in range(m):
                acc[i][j] += block[i][j]
    return tuple(tuple(r) for r in acc)


@_equation("EQ-MEAS-CAL-071")
def _observed_information(
    gain: Matrix,
    terms: Sequence[_Standard],
    sx: tuple[Matrix, ...],
    se_inv: Matrix,
) -> Matrix:
    """Return the Hessian of the profile negative log-likelihood.

    With ``M = G' Sigma_e^-1``, ``xt = (xi, 1)``, ``D[l, (j, k)] = M[l][j]
    xt_k - w_j [k = l]`` and ``V = Sigma_x - Sigma_x G' S^-1 G Sigma_x``, each
    standard contributes ``Sigma_e^-1 kron xt xt' - D' V D``
    [EQ-MEAS-CAL-071].

    Args:
        gain: Gain matrix ``G``.
        terms: Per-standard terms at ``G``.
        sx: Reference covariances.
        se_inv: ``Sigma_e^-1``.

    Returns:
        The observed information of the stacked coefficients.

    References:
        [EQ-MEAS-CAL-071].

    """
    p, q = len(gain), len(gain[0])
    w = q + 1
    m = p * w
    gt = transpose(gain)
    mm = matmul(gt, se_inv)
    acc = [[0.0] * m for _ in range(m)]
    for t, c in zip(terms, sx, strict=True):
        xt = (*t.adjusted, 1.0)
        outer = tuple(tuple(a * b for b in xt) for a in xt)
        base = _kron(se_inv, outer)
        gc = matmul(gain, c)
        v_core = matmul(matmul(gt, t.precision), gc)
        cgs = matmul(c, v_core)
        v = tuple(tuple(c[a][b] - cgs[a][b] for b in range(q)) for a in range(q))
        d = tuple(
            tuple(
                mm[level][j] * xt[k] - (t.weighted[j] if k == level else 0.0)
                for j in range(p)
                for k in range(w)
            )
            for level in range(q)
        )
        dt = transpose(d)
        corr = matmul(matmul(dt, v), d)
        for i in range(m):
            for j in range(m):
                acc[i][j] += base[i][j] - corr[i][j]
    return tuple(
        tuple(0.5 * (acc[i][j] + acc[j][i]) for j in range(m)) for i in range(m)
    )


@_equation("EQ-MEAS-CAL-071")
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
        [EQ-MEAS-CAL-071]. No other equation is evaluated.

    """
    return matvec(inverse_spd(matrix), rhs)


@dataclass(frozen=True)
class EivGainFit:
    """Errors-in-variables fit of the gain matrix and the offset.

    The stacked coefficient vector orders the channels one after the other,
    each as its ``q`` gains followed by its offset, as in
    :class:`~uncertis.measurement.calibration.calibration_matrix_gain.MatrixGainFit`.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        offset: The offsets ``b``.
        true_x: The adjusted true reference vectors ``xi_hat``.
        covariance: Inverse of the expected information, the covariance of
            the stacked coefficients.
        expected_information: ``sum_i S_i^-1 kron xt xt'``.
        observed_information: Hessian of the profile negative
            log-likelihood at the estimate.
        error_covariance: The stated ``Sigma_e``.
        reference_covariances: The ``Sigma_x,i`` of the standards.
        negative_log_likelihood: ``(1/2) sum r' S^-1 r`` at the estimate.
        step_size: Largest scaled change of the coefficients in the last
            Newton step (a convergence measure).
        alternating_iterations: Alternating minimisations performed.
        newton_iterations: Newton steps performed.
        converged: Whether the last Newton step was below the tolerance.
        n: Number of standards.

    References:
        [EQ-MEAS-CAL-070], [EQ-MEAS-CAL-071].

    """

    gain: Matrix
    offset: Vector
    true_x: Matrix
    covariance: Matrix
    expected_information: Matrix
    observed_information: Matrix
    error_covariance: Matrix
    reference_covariances: tuple[Matrix, ...]
    negative_log_likelihood: float
    step_size: float
    alternating_iterations: int
    newton_iterations: int
    converged: bool
    n: int

    @property
    @_equation("EQ-MEAS-CAL-070")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-070")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @property
    @_equation("EQ-MEAS-CAL-071")
    def observed_covariance(self) -> Matrix:
        """Return the inverse of the observed information.

        Raises:
            ValueError: If the observed information is not positive definite.

        References:
            [EQ-MEAS-CAL-071].

        """
        return inverse_spd(self.observed_information)

    @_equation("EQ-MEAS-CAL-070")
    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + b`` for a true reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-070].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        gx = matvec(self.gain, xs)
        return tuple(g + b for g, b in zip(gx, self.offset, strict=True))

    @_equation("EQ-MEAS-CAL-072")
    def as_matrix_gain_fit(self) -> MatrixGainFit:
        """Return the fit as a :class:`MatrixGainFit` for the inverse step.

        The covariance is that of the errors-in-variables coefficients; the
        field ``design_inverse`` is empty because no least-squares design
        exists for them, and ``dof`` is ``n - q - 1``.

        Returns:
            A fit with the stated error covariance.

        References:
            [EQ-MEAS-CAL-072].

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


@_equation("EQ-MEAS-CAL-070")
def _prepare(
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> tuple[Matrix, Matrix, tuple[Matrix, ...], Matrix, Matrix]:
    """Validate the data and the covariances.

    Args:
        x: Measured reference vectors.
        y: Readings.
        reference_covariance: Covariance specification of the references.
        error_covariance: Covariance of the reading errors.

    Returns:
        The reference matrix, the readings, the reference covariances,
        ``Sigma_e`` and ``Sigma_e^-1``.

    Raises:
        ValueError: If the shapes disagree or ``Sigma_e`` is not positive
            definite.

    References:
        [EQ-MEAS-CAL-070]. No other equation is evaluated.

    """
    xs, ys = _rows(x, "x"), _rows(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same number of standards")
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    sx = _reference_covariances(reference_covariance, n, q)
    se = _symmetric(error_covariance, p, "error_covariance")
    try:
        se_inv = inverse_spd(se)
    except ValueError as exc:
        raise ValueError("error_covariance must be positive definite") from exc
    return xs, ys, sx, se, se_inv


@_equation("EQ-MEAS-CAL-070")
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
        [EQ-MEAS-CAL-070]. No mathematical equation is evaluated.

    """
    g = _matrix(gain, "gain")
    b = _vector(offset, "offset")
    if len(g) != len(ys[0]) or len(g[0]) != len(xs[0]) or len(b) != len(g):
        raise ValueError("gain and offset disagree with the data in shape")
    return g, b


@_equation("EQ-MEAS-CAL-070")
@_scientific_method(
    "uncertis.eiv_gain_negative_log_likelihood",
    operation="measurement.calibration.eiv_gain_likelihood",
)
def eiv_gain_negative_log_likelihood(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> float:
    """Return the profile negative log-likelihood at given coefficients.

    ``(1/2) sum_i r_i' S_i^-1 r_i`` with ``r_i = y_i - G x_i - b`` and
    ``S_i = Sigma_e + G Sigma_x,i G'``, the joint likelihood of
    [EQ-MEAS-CAL-070] minimised over the true reference vectors, constants
    omitted.

    Args:
        gain: Gain matrix.
        offset: Offsets.
        x: Measured reference vectors.
        y: Readings.
        reference_covariance: A number or a sequence of numbers (one
            quantity), a ``q`` by ``q`` matrix or ``n`` such matrices.
        error_covariance: Positive-definite covariance of the reading errors.

    Returns:
        The objective.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-070].

    """
    xs, ys, sx, se, _ = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    return _objective(_standards(g, b, xs, ys, sx, se))


@_equation("EQ-MEAS-CAL-071")
@_scientific_method(
    "uncertis.eiv_gain_gradient",
    operation="measurement.calibration.eiv_gain_likelihood",
)
def eiv_gain_gradient(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> Vector:
    """Return the gradient of the profile negative log-likelihood.

    Entry ``(j, k)`` is ``-sum_i w_ij xi_ik`` with ``w = S^-1 r`` and
    ``xi = x + Sigma_x G' w``; the offset entry is ``-sum_i w_ij``
    [EQ-MEAS-CAL-071].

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
        [EQ-MEAS-CAL-071].

    """
    xs, ys, sx, se, _ = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    return _gradient(_standards(g, b, xs, ys, sx, se))


@_equation("EQ-MEAS-CAL-071")
@_scientific_method(
    "uncertis.eiv_gain_observed_information",
    operation="measurement.calibration.eiv_gain_information",
)
def eiv_gain_observed_information(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> Matrix:
    """Return the Hessian of the profile negative log-likelihood.

    The Schur complement of the joint Hessian in the true reference vectors,
    in closed form [EQ-MEAS-CAL-071].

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
        [EQ-MEAS-CAL-071].

    """
    xs, ys, sx, se, se_inv = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    terms = _standards(g, b, xs, ys, sx, se)
    return _observed_information(g, terms, sx, se_inv)


@_equation("EQ-MEAS-CAL-071")
@_scientific_method(
    "uncertis.eiv_gain_expected_information",
    operation="measurement.calibration.eiv_gain_information",
)
def eiv_gain_expected_information(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
) -> Matrix:
    """Return the expected information at given coefficients.

    ``sum_i S_i^-1 kron (xi_i, 1)(xi_i, 1)'`` with the adjusted true vectors
    at the stated coefficients [EQ-MEAS-CAL-071].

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
        [EQ-MEAS-CAL-071].

    """
    xs, ys, sx, se, _ = _prepare(x, y, reference_covariance, error_covariance)
    g, b = _coefficients(gain, offset, xs, ys)
    return _expected_information(_standards(g, b, xs, ys, sx, se))


@_equation("EQ-MEAS-CAL-071")
def _alternate(
    theta: Vector,
    p: int,
    q: int,
    xs: Matrix,
    ys: Matrix,
    sx: tuple[Matrix, ...],
    se: Matrix,
) -> Vector:
    """Return one alternating minimisation step.

    Given the coefficients the adjusted true vectors are exact; given them
    the coefficients are the least-squares regression of every channel on
    ``(xi, 1)`` [EQ-MEAS-CAL-071].

    Args:
        theta: Stacked coefficients.
        p: Number of channels.
        q: Number of quantities.
        xs: Measured reference vectors.
        ys: Readings.
        sx: Reference covariances.
        se: Error covariance of the readings.

    Returns:
        The updated stacked coefficients.

    Raises:
        ValueError: If the adjusted vectors do not span the design.

    References:
        [EQ-MEAS-CAL-071].

    """
    gain, offset = _unflatten(theta, p, q)
    terms = _standards(gain, offset, xs, ys, sx, se)
    design = tuple((*t.adjusted, 1.0) for t in terms)
    dt = transpose(design)
    c_inv = inverse_spd(matmul(dt, design))
    out: list[float] = []
    for j in range(p):
        col = tuple(row[j] for row in ys)
        out.extend(matvec(c_inv, matvec(dt, col)))
    return tuple(out)


@_equation("EQ-MEAS-CAL-070")
@_equation("EQ-MEAS-CAL-071")
@_scientific_method(
    "uncertis.eiv_gain_fit",
    operation="measurement.calibration.errors_in_variables_gain_estimation",
)
def eiv_gain_fit(
    x: Sequence[object],
    y: Sequence[object],
    reference_covariance: object,
    error_covariance: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-12,
) -> EivGainFit:
    """Fit ``y = G xi + b`` when the reference vectors carry known errors.

    The measured vectors are ``x_i = xi_i + d_i`` with ``d_i ~ N(0,
    Sigma_x,i)`` and the readings ``y_i = G xi_i + b + e_i`` with ``e_i ~
    N(0, Sigma_e)``. The joint likelihood in ``G``, ``b`` and every ``xi_i``
    is maximised: the exact minimisation over the true vectors gives
    ``(1/2) sum r' S^-1 r`` [EQ-MEAS-CAL-070]; the coefficients start from the
    least-squares fit that ignores ``Sigma_x`` (a stated ``Sigma_e``), improve
    by alternating exact minimisation, and finish by Newton steps with the
    observed information (Fisher scoring if it is not positive definite),
    each accepted only if the objective does not increase
    [EQ-MEAS-CAL-071]. The covariance is the inverse of the expected
    information at the estimate, the observed one is returned beside it.

    Args:
        x: ``n`` measured reference vectors (scalars allowed for ``q = 1``).
        y: ``n`` reading vectors (scalars allowed for ``p = 1``).
        reference_covariance: A number (one quantity, common), ``n`` numbers
            (one quantity), one ``q`` by ``q`` matrix (common) or ``n`` such
            matrices. Zero is allowed.
        error_covariance: Positive-definite ``p`` by ``p`` covariance of the
            reading errors.
        tolerance: Scaled Newton step at which the iteration stops.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, too few or degenerate.

    References:
        [EQ-MEAS-CAL-070], [EQ-MEAS-CAL-071].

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

    alternating = 0
    for _ in range(_MAX_ALTERNATING):
        alternating += 1
        new = _alternate(theta, p, q, xs, ys, sx, se)
        change = max(
            abs(a - b) / max(1.0, abs(a)) for a, b in zip(new, theta, strict=True)
        )
        theta = new
        if change < 1e-3:
            break

    gain, offset = _unflatten(theta, p, q)
    terms = _standards(gain, offset, xs, ys, sx, se)
    objective = _objective(terms)
    newton = 0
    step_size = math.inf
    for _ in range(_MAX_NEWTON):
        grad = _gradient(terms)
        info = _observed_information(gain, terms, sx, se_inv)
        try:
            step = _solve_theta(info, grad)
        except ValueError:
            step = _solve_theta(_expected_information(terms), grad)
        scale = max(1.0, max(abs(v) for v in theta))
        step_size = max(abs(v) for v in step) / scale
        if step_size < tol:
            newton += 1
            theta = tuple(a - s for a, s in zip(theta, step, strict=True))
            gain, offset = _unflatten(theta, p, q)
            terms = _standards(gain, offset, xs, ys, sx, se)
            objective = _objective(terms)
            break
        factor = 1.0
        accepted = False
        for _ in range(30):
            trial = tuple(a - factor * s for a, s in zip(theta, step, strict=True))
            tg, tb = _unflatten(trial, p, q)
            try:
                tt = _standards(tg, tb, xs, ys, sx, se)
            except ValueError:
                factor *= 0.5
                continue
            value = _objective(tt)
            if value <= objective + 1e-14 * abs(objective):
                theta, gain, offset, terms, objective = trial, tg, tb, tt, value
                accepted = True
                break
            factor *= 0.5
        newton += 1
        if not accepted:
            break
    expected = _expected_information(terms)
    observed = _observed_information(gain, terms, sx, se_inv)
    return EivGainFit(
        gain=gain,
        offset=offset,
        true_x=tuple(t.adjusted for t in terms),
        covariance=inverse_spd(expected),
        expected_information=expected,
        observed_information=observed,
        error_covariance=se,
        reference_covariances=sx,
        negative_log_likelihood=objective,
        step_size=step_size,
        alternating_iterations=alternating,
        newton_iterations=newton,
        converged=step_size < tol,
        n=n,
    )


@_equation("EQ-MEAS-CAL-072")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (13)",
    review="locator_checked",
    relation="background",
    note=(
        "Annex H.3 covers least-squares calibration; a matching errors-in-variables "
        "gain inversion was not located. The locator names the GUM propagation law the "
        "code applies, read in the archived open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.eiv_gain_inverse_prediction",
    operation="measurement.calibration.gain_inverse_prediction",
)
def eiv_gain_inverse_prediction(
    fit: EivGainFit,
    y_new: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    weights: Sequence[Sequence[float]] | None = None,
) -> MatrixGainInverse:
    """Invert an errors-in-variables calibration for a new reading.

    The estimate and the first-order covariance are those of
    :func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_inverse_prediction`
    with the covariance of the errors-in-variables coefficients in place of
    the least-squares one [EQ-MEAS-CAL-072]. The error covariance is stated,
    so the joint region uses the chi-square radius.

    Args:
        fit: The errors-in-variables fit.
        y_new: The new reading, ``p`` values.
        new_covariance: ``p`` by ``p`` covariance of the new reading.
        weights: Optional positive-definite weight matrix of the inversion.

    Returns:
        The estimate, its covariance and the Jacobians.

    Raises:
        ValueError: If the shapes disagree or the gain has less than full
            column rank.

    References:
        [EQ-MEAS-CAL-072], [REF-JCGM-100-2008, Section 5.2.2, Eq. (13)].

    """
    return matrix_gain_inverse_prediction(
        fit.as_matrix_gain_fit(), y_new, new_covariance, weights=weights
    )


@dataclass(frozen=True)
class EivGainCoverageStudy:
    """Seeded coverage of the inverse prediction with errors in the standards.

    Attributes:
        coverage: Share of replications whose region from the
            errors-in-variables fit contains the true ``x``.
        naive_coverage: The same share for the fit that ignores the errors in
            the reference vectors.
        mcse: Monte Carlo standard error of ``coverage``.
        naive_mcse: Monte Carlo standard error of ``naive_coverage``.
        level: Nominal level.
        replications: Number of replications.
        bias: Mean of ``x_hat - x_true`` for the errors-in-variables fit.
        naive_bias: The same mean for the naive fit.
        bias_mcse: Monte Carlo standard errors of ``bias``.
        naive_bias_mcse: Monte Carlo standard errors of ``naive_bias``.
        mean_predicted_covariance: Mean of the first-order covariances.
        empirical_covariance: Sample covariance of ``x_hat - x_true``.
        not_converged: Replications whose Newton iteration did not converge.

    References:
        [EQ-MEAS-CAL-073].

    """

    coverage: float
    naive_coverage: float
    mcse: float
    naive_mcse: float
    level: float
    replications: int
    bias: Vector
    naive_bias: Vector
    bias_mcse: Vector
    naive_bias_mcse: Vector
    mean_predicted_covariance: Matrix
    empirical_covariance: Matrix
    not_converged: int


@_equation("EQ-MEAS-CAL-073")
@_scientific_method(
    "uncertis.eiv_gain_coverage_study",
    operation="measurement.calibration.inverse_coverage_simulation",
)
def eiv_gain_coverage_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    reference_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    true_x: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    replications: int = 300,
    seed: int | RandomStream | None = None,
) -> EivGainCoverageStudy:
    """Simulate the inverse prediction when the standards are measured.

    Each replication keeps the true vectors ``design`` fixed, draws the
    measured vectors ``x_i = xi_i + d_i`` with ``d_i ~ N(0, Sigma_x)`` and the
    readings from the model, fits the errors-in-variables calibration and the
    naive least-squares calibration on ``(x_i, y_i)``, draws a new reading at
    ``true_x`` and records whether each joint region contains ``true_x``
    [EQ-MEAS-CAL-073].

    Args:
        gain: True ``p`` by ``q`` gain matrix.
        offset: True offsets.
        design: ``n`` true reference vectors of the standards.
        reference_covariance: Common ``q`` by ``q`` covariance of the errors
            in the measured reference vectors.
        error_covariance: Covariance of the reading errors.
        true_x: The unknown ``x`` of the new reading.
        new_covariance: Error covariance of the new reading.
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-073].

    """
    g = _matrix(gain, "gain")
    p, q = len(g), len(g[0])
    b = _vector(offset, "offset")
    xi = _rows(design, "design")
    x0 = _vector(true_x, "true_x")
    if len(b) != p or len(x0) != q or len(xi[0]) != q:
        raise ValueError("gain, offset, design and true_x disagree in shape")
    sx = _symmetric(reference_covariance, q, "reference_covariance")
    se = _symmetric(error_covariance, p, "error_covariance")
    s0 = _symmetric(new_covariance, p, "new_covariance")
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    rng = resolve_stream(seed).child("eiv-gain-coverage").generator()
    lx, le, l0 = (cholesky_semidefinite(m) for m in (sx, se, s0))
    mean_rows = tuple(
        tuple(a + c for a, c in zip(matvec(g, row), b, strict=True)) for row in xi
    )
    mean_new = tuple(a + c for a, c in zip(matvec(g, x0), b, strict=True))
    hits = naive_hits = bad = 0
    sums = [[0.0] * q, [0.0] * q]
    squares = [[0.0] * q, [0.0] * q]
    pred = [[0.0] * q for _ in range(q)]
    outer = [[0.0] * q for _ in range(q)]
    for _ in range(replications):
        xm = tuple(
            tuple(a + e for a, e in zip(row, _gauss_vector(rng, lx), strict=True))
            for row in xi
        )
        ys = tuple(
            tuple(m + e for m, e in zip(row, _gauss_vector(rng, le), strict=True))
            for row in mean_rows
        )
        y0 = tuple(m + e for m, e in zip(mean_new, _gauss_vector(rng, l0), strict=True))
        fit = eiv_gain_fit(xm, ys, sx, se)
        if not fit.converged:
            bad += 1
        inv = eiv_gain_inverse_prediction(fit, y0, s0)
        naive = matrix_gain_inverse_prediction(
            matrix_gain_fit(xm, ys, error_covariance=se), y0, s0
        )
        hits += inv.contains(x0, lv)
        naive_hits += naive.contains(x0, lv)
        for idx, est in enumerate((inv, naive)):
            for i in range(q):
                d = est.x[i] - x0[i]
                sums[idx][i] += d
                squares[idx][i] += d * d
        d0 = [a - c for a, c in zip(inv.x, x0, strict=True)]
        for i in range(q):
            for k in range(q):
                outer[i][k] += d0[i] * d0[k]
                pred[i][k] += inv.covariance[i][k]
    r = replications
    c1, c2 = hits / r, naive_hits / r
    means = tuple(tuple(s / r for s in row) for row in sums)
    mcses = tuple(
        tuple(
            math.sqrt(max(0.0, squares[idx][i] / r - means[idx][i] ** 2) / (r - 1))
            for i in range(q)
        )
        for idx in range(2)
    )
    emp = tuple(
        tuple((outer[i][k] - sums[0][i] * sums[0][k] / r) / (r - 1) for k in range(q))
        for i in range(q)
    )
    return EivGainCoverageStudy(
        coverage=c1,
        naive_coverage=c2,
        mcse=math.sqrt(c1 * (1.0 - c1) / r),
        naive_mcse=math.sqrt(c2 * (1.0 - c2) / r),
        level=lv,
        replications=r,
        bias=means[0],
        naive_bias=means[1],
        bias_mcse=mcses[0],
        naive_bias_mcse=mcses[1],
        mean_predicted_covariance=tuple(
            tuple(pred[i][k] / r for k in range(q)) for i in range(q)
        ),
        empirical_covariance=emp,
        not_converged=bad,
    )
