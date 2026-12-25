"""Reading covariances of the matrix-gain model: estimated and per standard.

The matrix-gain model ``y = G x + b + e`` of
:mod:`~uncertis.measurement.calibration.calibration_matrix_gain` takes the covariance
``Sigma`` of the reading errors as stated, or estimates it from the residuals
of a single reading per standard. This module adds two cases.

- :func:`replicate_gain_fit` fits the model to ``m_i`` replicate readings of
  each standard ``i``. The covariance is estimated by maximum likelihood with
  iterated generalised least squares, by the unbiased version of it, or by the
  pooled within-standard covariance alone [EQ-MEAS-CAL-090]. The gain does
  not depend on the covariance, so the first-order correction of the gain
  covariance for the estimated covariance is zero; the inverse prediction
  :func:`replicate_gain_inverse_prediction` carries the first-order term of
  the estimated weights and a Hotelling reference law for the joint region
  [EQ-MEAS-CAL-091]. The new reading may itself be the mean of several
  replicates.
- :func:`per_standard_gain_fit` fits the model when every standard has its own
  known reading covariance ``Sigma_i``, by generalised least squares
  [EQ-MEAS-CAL-092].

Both fits convert to :class:`~uncertis.measurement.MatrixGainFit` so that the
inverse prediction and the joint region of the common-covariance model apply.
Two seeded studies compare the coverage of the joint region with and without
the corrections [EQ-MEAS-CAL-093]. The formulas are derived here; no published
source was read for them. The module is standard library only and sits in
layer 5.

References:
    [EQ-MEAS-CAL-090], [EQ-MEAS-CAL-091], [EQ-MEAS-CAL-092],
    [EQ-MEAS-CAL-093], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import integer_at_least, known_number
from uncertis.core._dense import zeros as _zeros
from uncertis.measurement.calibration.calibration_matrix_gain import (
    MatrixGainFit,
    _covariance,
    _gauss_vector,
    _rows,
    _vector,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
)
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    inverse_spd,
    log_det_spd,
    matmul,
    matvec,
    solve_spd,
    transpose,
)
from uncertis.stats.distributions import ChiSquare, FisherF

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

_ESTIMATORS = ("ml", "unbiased", "pooled")


@_equation("EQ-MEAS-CAL-090")
def _freeze(rows: Sequence[Sequence[float]]) -> Matrix:
    """Return a matrix of lists as nested tuples.

    Args:
        rows: Matrix rows.

    Returns:
        The same entries as tuples.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    return tuple(tuple(r) for r in rows)


@_equation("EQ-MEAS-CAL-060")
@_equation("EQ-MEAS-CAL-090")
def _kron(left: Matrix, right: Matrix) -> Matrix:
    """Return the Kronecker product ``left kron right``.

    Args:
        left: Matrix whose entries scale the blocks.
        right: Block matrix.

    Returns:
        The product, ordered so that entry ``(j k, l s)`` is
        ``left[j][l] * right[k][s]``.

    References:
        [EQ-MEAS-CAL-090]. The stacked ordering of [EQ-MEAS-CAL-060].

    """
    return tuple(
        tuple(a * b for a in lrow for b in rrow) for lrow in left for rrow in right
    )


@_equation("EQ-MEAS-CAL-090")
def _symmetric_part(matrix: Matrix) -> Matrix:
    """Return ``(M + M') / 2``.

    Args:
        matrix: Square matrix.

    Returns:
        The symmetric part.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    n = len(matrix)
    return tuple(
        tuple(0.5 * (matrix[i][k] + matrix[k][i]) for k in range(n)) for i in range(n)
    )


@_equation("EQ-MEAS-CAL-060")
def _coefficient_matrix(theta: Vector, p: int, width: int) -> Matrix:
    """Return the ``p`` by ``q + 1`` coefficient matrix of a stacked vector.

    Args:
        theta: Stacked coefficients, channel after channel.
        p: Number of channels.
        width: ``q + 1``.

    Returns:
        The matrix ``[G b]``.

    References:
        [EQ-MEAS-CAL-060]. No other equation is evaluated.

    """
    return tuple(tuple(theta[j * width : (j + 1) * width]) for j in range(p))


@_equation("EQ-MEAS-CAL-060")
def _augment(xs: Matrix) -> Matrix:
    """Return the reference vectors with a trailing one.

    Args:
        xs: Reference vectors.

    Returns:
        The design rows ``(x_i', 1)``.

    References:
        [EQ-MEAS-CAL-060]. No other equation is evaluated.

    """
    return tuple(tuple(row) + (1.0,) for row in xs)


@_equation("EQ-MEAS-CAL-090")
def _check_estimator(estimator: str) -> None:
    """Raise unless the estimator name is known.

    Args:
        estimator: Name of the covariance estimator.

    Raises:
        ValueError: If the name is not ``"ml"``, ``"unbiased"`` or
            ``"pooled"``.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    if estimator not in _ESTIMATORS:
        raise ValueError(f"estimator must be one of {_ESTIMATORS}")


@_equation("EQ-MEAS-CAL-090")
def _groups(replicates: Sequence[object]) -> tuple[Matrix, ...]:
    """Return the replicate readings of each standard as matrices.

    Args:
        replicates: For every standard, a sequence of reading vectors (or of
            scalars for one channel).

    Returns:
        One ``m_i`` by ``p`` matrix per standard.

    Raises:
        ValueError: If a standard has no readings or the channel counts
            differ.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    out: list[Matrix] = []
    for item in replicates:
        if not isinstance(item, Sequence) or isinstance(item, str):
            raise ValueError("replicates must hold one sequence per standard")
        out.append(_rows(item, "replicates"))
    if not out:
        raise ValueError("replicates must not be empty")
    if any(len(g[0]) != len(out[0][0]) for g in out):
        raise ValueError("every reading must have the same number of channels")
    return tuple(out)


@dataclass(frozen=True)
class _Sufficient:
    """Sufficient statistics of replicate readings of the standards.

    Attributes:
        design: Augmented design rows ``(x_i', 1)``.
        counts: Replicates ``m_i`` of every standard.
        means: Mean reading of every standard.
        within: Within-standard cross-product matrix ``W``.
        gram: ``C = sum m_i xt_i xt_i'``.
        cross: ``T = sum m_i ybar_i xt_i'``, ``p`` by ``q + 1``.

    References:
        [EQ-MEAS-CAL-090].

    """

    design: Matrix
    counts: tuple[int, ...]
    means: Matrix
    within: Matrix
    gram: Matrix
    cross: Matrix


@_equation("EQ-MEAS-CAL-090")
def _sufficient(x: Sequence[object], replicates: Sequence[object]) -> _Sufficient:
    """Collect the sufficient statistics of a replicate calibration.

    Args:
        x: ``n`` reference vectors.
        replicates: Replicate readings of every standard.

    Returns:
        The statistics.

    Raises:
        ValueError: If the counts differ or fewer than ``q + 1`` standards
            are given.

    References:
        [EQ-MEAS-CAL-090].

    """
    xs = _rows(x, "x")
    groups = _groups(replicates)
    if len(xs) != len(groups):
        raise ValueError("x and replicates must have the same number of standards")
    n, q, p = len(xs), len(xs[0]), len(groups[0][0])
    if n < q + 1:
        raise ValueError(f"at least {q + 1} reference standards are required")
    design = _augment(xs)
    counts = tuple(len(g) for g in groups)
    means = tuple(
        tuple(math.fsum(row[j] for row in g) / len(g) for j in range(p)) for g in groups
    )
    within = _zeros(p, p)
    for g, mean in zip(groups, means, strict=True):
        for row in g:
            for j in range(p):
                for m in range(p):
                    within[j][m] += (row[j] - mean[j]) * (row[m] - mean[m])
    width = q + 1
    gram = _zeros(width, width)
    cross = _zeros(p, width)
    for d, m_i, mean in zip(design, counts, means, strict=True):
        for k in range(width):
            for s in range(width):
                gram[k][s] += m_i * d[k] * d[s]
            for j in range(p):
                cross[j][k] += m_i * mean[j] * d[k]
    return _Sufficient(
        design=design,
        counts=counts,
        means=means,
        within=_freeze(within),
        gram=_freeze(gram),
        cross=_freeze(cross),
    )


@_equation("EQ-MEAS-CAL-090")
def _gls(stats: _Sufficient, precision: Matrix) -> Matrix:
    """Return the generalised least-squares coefficients for a precision.

    The normal equations are ``(Sigma^-1 kron C) theta = vec(Sigma^-1 T)``.

    Args:
        stats: Sufficient statistics.
        precision: ``Sigma^-1``.

    Returns:
        The ``p`` by ``q + 1`` matrix ``[G b]``.

    References:
        [EQ-MEAS-CAL-090].

    """
    p, width = len(precision), len(stats.gram)
    info = _kron(precision, stats.gram)
    rhs_rows = matmul(precision, stats.cross)
    rhs = tuple(v for row in rhs_rows for v in row)
    theta = solve_spd(info, rhs)
    return _coefficient_matrix(theta, p, width)


@_equation("EQ-MEAS-CAL-090")
def _lack_of_fit(stats: _Sufficient, coef: Matrix) -> Matrix:
    """Return ``L = sum m_i r_i r_i'`` for the residuals of the mean readings.

    Args:
        stats: Sufficient statistics.
        coef: The matrix ``[G b]``.

    Returns:
        The ``p`` by ``p`` weighted cross-product matrix of the residuals.

    References:
        [EQ-MEAS-CAL-090].

    """
    p = len(coef)
    out = _zeros(p, p)
    for d, m_i, mean in zip(stats.design, stats.counts, stats.means, strict=True):
        fitted = matvec(coef, d)
        r = tuple(a - b for a, b in zip(mean, fitted, strict=True))
        for j in range(p):
            for m in range(p):
                out[j][m] += m_i * r[j] * r[m]
    return _freeze(out)


@_equation("EQ-MEAS-CAL-090")
def _add(left: Matrix, right: Matrix, scale: float) -> Matrix:
    """Return ``(left + right) * scale`` entrywise.

    Args:
        left: First matrix.
        right: Second matrix of the same shape.
        scale: Factor.

    Returns:
        The scaled sum.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    return tuple(
        tuple(scale * (a + b) for a, b in zip(r1, r2, strict=True))
        for r1, r2 in zip(left, right, strict=True)
    )


@_equation("EQ-MEAS-CAL-090")
@_scientific_method(
    "uncertis.replicate_gain_log_likelihood",
    operation="measurement.calibration.gain_log_likelihood",
)
def replicate_gain_log_likelihood(
    x: Sequence[object],
    replicates: Sequence[object],
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> float:
    """Return the Gaussian log-likelihood of replicate readings.

    ``l = -(1/2) [N p log(2 pi) + N log det Sigma + sum_{i,k} (y_ik - G x_i -
    b)' Sigma^-1 (y_ik - G x_i - b)]`` with ``N`` the number of readings
    [EQ-MEAS-CAL-090]. The quadratic form is evaluated from the within and
    lack-of-fit cross-products, which is exact because the cross term of each
    standard vanishes.

    Args:
        x: ``n`` reference vectors.
        replicates: Replicate readings of every standard.
        gain: ``p`` by ``q`` gain matrix.
        offset: ``p`` offsets.
        covariance: ``p`` by ``p`` positive-definite reading covariance.

    Returns:
        The log-likelihood.

    Raises:
        ValueError: If the shapes disagree or the covariance is not positive
            definite.

    References:
        [EQ-MEAS-CAL-090].

    """
    stats = _sufficient(x, replicates)
    g = _rows(gain, "gain")
    b = _vector(offset, "offset")
    p, q = len(stats.means[0]), len(stats.design[0]) - 1
    if len(g) != p or len(g[0]) != q or len(b) != p:
        raise ValueError("gain and offset must match the readings and references")
    sigma = _covariance(covariance, p, "covariance")
    coef = tuple(tuple(g[j]) + (b[j],) for j in range(p))
    total = _add(stats.within, _lack_of_fit(stats, coef), 1.0)
    try:
        prec = inverse_spd(sigma)
        logdet = log_det_spd(sigma)
    except ValueError as exc:
        raise ValueError("covariance must be positive definite") from exc
    quad = math.fsum(prec[j][m] * total[j][m] for j in range(p) for m in range(p))
    n_total = sum(stats.counts)
    return -0.5 * (n_total * (p * math.log(2.0 * math.pi) + logdet) + quad)


@dataclass(frozen=True)
class ReplicateGainFit:
    """Matrix-gain fit to replicate readings with an estimated covariance.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        offset: The offsets ``b``.
        covariance: Covariance ``Sigma kron (X'MX)^-1`` of the stacked
            coefficients, ordered as in
            :class:`~uncertis.measurement.MatrixGainFit`.
        error_covariance: The reading covariance ``Sigma`` used.
        design_inverse: ``(X'MX)^-1`` with ``M = diag(m_i)``.
        counts: Replicates ``m_i`` of every standard.
        within: Within-standard cross-product matrix ``W``.
        lack_of_fit: ``sum m_i r_i r_i'`` of the mean-reading residuals.
        estimator: ``"ml"``, ``"unbiased"``, ``"pooled"`` or ``"stated"``.
        covariance_estimated: Whether ``Sigma`` was estimated.
        iterations: Passes of the iterated generalised least squares.
        converged: Whether the relative change of ``Sigma`` fell below the
            tolerance.
        dof: Degrees of freedom of the covariance estimate, ``N - q - 1``
            (``N - n`` for the pooled estimator).
        log_likelihood: Log-likelihood at the fit.
        n: Number of standards.

    References:
        [EQ-MEAS-CAL-090], [EQ-MEAS-CAL-091].

    """

    gain: Matrix
    offset: Vector
    covariance: Matrix
    error_covariance: Matrix
    design_inverse: Matrix
    counts: tuple[int, ...]
    within: Matrix
    lack_of_fit: Matrix
    estimator: str
    covariance_estimated: bool
    iterations: int
    converged: bool
    dof: int
    log_likelihood: float
    n: int

    @property
    @_equation("EQ-MEAS-CAL-090")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-090")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @property
    @_equation("EQ-MEAS-CAL-090")
    def n_readings(self) -> int:
        """Return the total number of readings ``N``.

        References:
            [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

        """
        return sum(self.counts)

    @property
    @_equation("EQ-MEAS-CAL-090")
    def within_covariance(self) -> Matrix | None:
        """Return the pooled within-standard covariance ``W / (N - n)``.

        Returns:
            The matrix, or ``None`` when every standard has one reading.

        References:
            [EQ-MEAS-CAL-090].

        """
        dof = self.n_readings - self.n
        if dof <= 0:
            return None
        return tuple(tuple(v / dof for v in row) for row in self.within)

    @_equation("EQ-MEAS-CAL-090")
    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + b`` for a reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-090].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        gx = matvec(self.gain, xs)
        return tuple(g + b for g, b in zip(gx, self.offset, strict=True))

    @_equation("EQ-MEAS-CAL-090")
    def as_matrix_gain_fit(self) -> MatrixGainFit:
        """Return the fit as a :class:`MatrixGainFit` for the inverse step.

        Returns:
            A fit with the covariance of this fit, ``error_known`` false for
            an estimated covariance and ``dof`` the degrees of freedom of the
            estimate.

        References:
            [EQ-MEAS-CAL-090].

        """
        return MatrixGainFit(
            gain=self.gain,
            offset=self.offset,
            covariance=self.covariance,
            error_covariance=self.error_covariance,
            error_known=not self.covariance_estimated,
            design_inverse=self.design_inverse,
            n=self.n,
            dof=self.dof,
        )


@_equation("EQ-MEAS-CAL-090")
@_scientific_method(
    "uncertis.replicate_gain_fit", operation="measurement.calibration.gain_fit"
)
def replicate_gain_fit(
    x: Sequence[object],
    replicates: Sequence[object],
    *,
    covariance: Sequence[Sequence[float]] | None = None,
    estimator: str = "ml",
    tolerance: float = 1e-12,
    max_iterations: int = 100,
) -> ReplicateGainFit:
    """Fit ``y = G x + b`` to replicate readings with an estimated covariance.

    Standard ``i`` has ``m_i`` readings ``y_ik ~ N(G x_i + b, Sigma)``. With
    ``W`` the within-standard cross-products, ``r_i = ybar_i - G x_i - b`` and
    ``L = sum m_i r_i r_i'``, the iteration alternates the generalised
    least-squares gain for the current ``Sigma`` and the update
    ``Sigma = (W + L) / N`` (``"ml"``), ``(W + L) / (N - q - 1)``
    (``"unbiased"``, the estimate whose expectation is ``Sigma``) or
    ``W / (N - n)`` (``"pooled"``, which ignores the lack of fit). Because
    every channel has the same design, the gain does not depend on ``Sigma``:
    the iteration reaches its fixed point at the first update and the second
    pass confirms it. With a stated ``covariance`` there is no iteration and
    the fit is the known-covariance fit of the mean readings with covariance
    ``Sigma / m_i`` [EQ-MEAS-CAL-090].

    Args:
        x: ``n`` exact reference vectors of ``q`` values.
        replicates: For every standard a sequence of its reading vectors
            (scalars for one channel).
        covariance: Stated ``p`` by ``p`` reading covariance held fixed.
        estimator: ``"ml"``, ``"unbiased"`` or ``"pooled"``; ignored with a
            stated covariance.
        tolerance: Relative change of ``Sigma`` that stops the iteration.
        max_iterations: Largest number of passes.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, the design is singular or the
            readings are too few for a positive-definite estimate.

    References:
        [EQ-MEAS-CAL-090].

    """
    known_number(tolerance, "tolerance")
    integer_at_least(max_iterations, "max_iterations", 0)
    _check_estimator(estimator)
    stats = _sufficient(x, replicates)
    n, width = len(stats.design), len(stats.gram)
    p, q = len(stats.means[0]), width - 1
    n_total = sum(stats.counts)
    try:
        c_inv = inverse_spd(stats.gram)
    except ValueError as exc:
        raise ValueError("the reference vectors do not span the design") from exc
    estimated = covariance is None
    if estimated:
        denom = {
            "ml": n_total,
            "unbiased": n_total - q - 1,
            "pooled": n_total - n,
        }[estimator]
        if denom <= 0:
            raise ValueError("too few readings for the covariance estimator")
        dof = n_total - n if estimator == "pooled" else n_total - q - 1
        sigma: Matrix
        if n_total > n:
            sigma = tuple(tuple(v / (n_total - n) for v in r) for r in stats.within)
        else:
            sigma = tuple(
                tuple(1.0 if i == j else 0.0 for j in range(p)) for i in range(p)
            )
        label = estimator
    else:
        denom = 0
        dof = n_total - q - 1
        sigma = _covariance(covariance or (), p, "covariance")
        label = "stated"
    iterations, converged = 0, not estimated
    while estimated and iterations < max_iterations:
        iterations += 1
        coef = _gls(stats, _spd_inverse(sigma))
        cross = (
            stats.within
            if estimator == "pooled"
            else _add(stats.within, _lack_of_fit(stats, coef), 1.0)
        )
        new = tuple(tuple(v / denom for v in row) for row in cross)
        change = max(
            abs(new[j][m] - sigma[j][m]) / max(abs(sigma[j][m]), 1e-300)
            for j in range(p)
            for m in range(p)
        )
        sigma = _symmetric_part(new)
        if change <= tolerance:
            converged = True
            break
    coef = _gls(stats, _spd_inverse(sigma))
    lof = _lack_of_fit(stats, coef)
    cov = _kron(sigma, c_inv)
    return ReplicateGainFit(
        gain=tuple(tuple(r[:q]) for r in coef),
        offset=tuple(r[q] for r in coef),
        covariance=cov,
        error_covariance=sigma,
        design_inverse=c_inv,
        counts=stats.counts,
        within=stats.within,
        lack_of_fit=lof,
        estimator=label,
        covariance_estimated=estimated,
        iterations=iterations,
        converged=converged,
        dof=dof,
        log_likelihood=replicate_gain_log_likelihood(
            x,
            replicates,
            tuple(tuple(r[:q]) for r in coef),
            [r[q] for r in coef],
            sigma,
        ),
        n=n,
    )


@_equation("EQ-MEAS-CAL-090")
def _spd_inverse(matrix: Matrix) -> Matrix:
    """Return the inverse of a covariance, with a clear error if singular.

    Args:
        matrix: Symmetric matrix.

    Returns:
        The inverse.

    Raises:
        ValueError: If the matrix is not positive definite.

    References:
        [EQ-MEAS-CAL-090]. No other equation is evaluated.

    """
    try:
        return inverse_spd(matrix)
    except ValueError as exc:
        raise ValueError(
            "the reading covariance is not positive definite (too few readings "
            "or a channel without variation)"
        ) from exc


@dataclass(frozen=True)
class ReplicateGainInverse:
    """Inverse prediction with an estimated reading covariance.

    Attributes:
        x: The estimate ``(G'WG)^-1 G'W (y0 - b)``.
        covariance_plugin: First-order covariance of
            :func:`~uncertis.measurement.matrix_gain_inverse_prediction` with
            the estimated covariance inserted.
        correction: First-order term for the estimated weights,
            ``M V M'``; zero when the weights are given, ``p = q`` or the
            covariance was stated.
        covariance: ``covariance_plugin + correction``.
        residual: ``y0 - b - G x``.
        weights: The weight matrix ``W`` used.
        parameter_jacobian: ``dx / d(stacked coefficients)``.
        reading_jacobian: ``dx / dy0``.
        error_known: Whether the covariance was stated.
        dof: Degrees of freedom of the covariance estimate.
        new_replicates: Readings averaged in the new reading.

    References:
        [EQ-MEAS-CAL-091].

    """

    x: Vector
    covariance_plugin: Matrix
    correction: Matrix
    covariance: Matrix
    residual: Vector
    weights: Matrix
    parameter_jacobian: Matrix
    reading_jacobian: Matrix
    error_known: bool
    dof: int
    new_replicates: int

    @property
    @_equation("EQ-MEAS-CAL-091")
    def u_x(self) -> Vector:
        """Return the standard uncertainties of ``x`` with the correction.

        References:
            [EQ-MEAS-CAL-091]. No other equation is evaluated.

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(len(self.x)))

    @_equation("EQ-MEAS-CAL-091")
    def mahalanobis_squared(
        self, x_true: Sequence[float], *, corrected: bool = True
    ) -> float:
        """Return ``(x - x_hat)' C^-1 (x - x_hat)`` for a candidate ``x``.

        Args:
            x_true: Candidate vector of ``q`` values.
            corrected: Use the covariance with the first-order term, else the
                plug-in covariance.

        Returns:
            The squared Mahalanobis distance.

        Raises:
            ValueError: If the length is wrong or the covariance is singular.

        References:
            [EQ-MEAS-CAL-091].

        """
        xt = _vector(x_true, "x_true")
        if len(xt) != len(self.x):
            raise ValueError("x_true must have one value per input")
        d = tuple(a - b for a, b in zip(xt, self.x, strict=True))
        cov = self.covariance if corrected else self.covariance_plugin
        pd = matvec(inverse_spd(cov), d)
        return math.fsum(a * b for a, b in zip(d, pd, strict=True))

    @_equation("EQ-MEAS-CAL-091")
    def region_radius_squared(
        self, level: float = 0.95, *, corrected: bool = True
    ) -> float:
        """Return the squared radius of the joint region at a level.

        A stated covariance, or ``corrected=False``, gives the chi-square
        quantile with ``q`` degrees of freedom (the estimate treated as the
        truth). Otherwise the radius is Hotelling's, ``q nu / (nu - q + 1)``
        times the F quantile with ``(q, nu - q + 1)`` degrees of freedom,
        exact to first order when ``p = q`` [EQ-MEAS-CAL-091].

        Args:
            level: Coverage level in ``(0, 1)``.
            corrected: Use the Hotelling radius for an estimated covariance.

        Returns:
            The squared radius.

        Raises:
            ValueError: If the level is not in ``(0, 1)`` or the degrees of
                freedom are fewer than ``q``.

        References:
            [EQ-MEAS-CAL-091].

        """
        lv = require_finite_real(level, name="level")
        if not 0.0 < lv < 1.0:
            raise ValueError("level must be in (0, 1)")
        q = len(self.x)
        if self.error_known or not corrected:
            return float(ChiSquare(q).quantile(lv))
        if self.dof < q:
            raise ValueError("the covariance has too few degrees of freedom")
        d2 = self.dof - q + 1
        return q * self.dof / d2 * float(FisherF(q, d2).quantile(lv))

    @_equation("EQ-MEAS-CAL-091")
    def contains(
        self, x_true: Sequence[float], level: float = 0.95, *, corrected: bool = True
    ) -> bool:
        """Return whether a candidate ``x`` lies in the joint region.

        Args:
            x_true: Candidate vector.
            level: Coverage level in ``(0, 1)``.
            corrected: Use the corrected covariance and radius.

        Returns:
            ``True`` when the squared distance is at most the radius.

        References:
            [EQ-MEAS-CAL-091].

        """
        return self.mahalanobis_squared(
            x_true, corrected=corrected
        ) <= self.region_radius_squared(level, corrected=corrected)


@_equation("EQ-MEAS-CAL-091")
@_source(
    "REF-JCGM-100-2008",
    where="Section 4.2.3, Eq. (5)",
    review="equation_read",
    relation="background",
    note=(
        "A matching inverse calibration with replicate-level gain structure was not "
        "located. The locator names the GUM propagation law the code applies, read in "
        "the archived open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.replicate_gain_inverse_prediction",
    operation="measurement.calibration.inverse_prediction",
)
def replicate_gain_inverse_prediction(
    fit: ReplicateGainFit,
    y_new: Sequence[float],
    *,
    new_replicates: int = 1,
    weights: Sequence[Sequence[float]] | None = None,
) -> ReplicateGainInverse:
    """Invert a replicate calibration for a new reading.

    The new reading is the mean of ``m0`` replicates with covariance
    ``Sigma0 = Sigma / m0``. The plug-in covariance is that of
    :func:`~uncertis.measurement.matrix_gain_inverse_prediction` with the
    estimated ``Sigma0``. With the default weight ``W = Sigma0^-1`` (and
    ``p > q``) the estimate also depends on ``Sigma_hat``: the implicit
    differential of ``G' W (s - G x) = 0`` is ``dx = -M dSigma0 u`` with
    ``M = A^-1 G' W``, ``A = G' W G`` and ``u = W r``. Treating ``Sigma_hat``
    as Wishart with ``nu`` degrees of freedom independent of the reading, the
    conditional covariance of ``dSigma0 u`` is
    ``V = (Sigma0 (u' Sigma0 u) + Sigma0 u u' Sigma0) / nu`` and the
    first-order term is ``M V M'``. Because ``G' u = 0`` this equals
    ``(r' W r / nu) A^-1`` [EQ-MEAS-CAL-091].

    Args:
        fit: The replicate calibration.
        y_new: The new reading (the mean of ``new_replicates`` readings),
            ``p`` values.
        new_replicates: Number ``m0`` of readings averaged in ``y_new``.
        weights: Optional weight matrix; it is then not estimated, and the
            first-order term is zero.

    Returns:
        The estimate, its covariances and the Jacobians.

    Raises:
        ValueError: If the shapes disagree, ``new_replicates`` is less than
            one, ``G`` has less than full column rank or the weights are not
            positive definite.

    References:
        [EQ-MEAS-CAL-091], [REF-JCGM-100-2008, Section 4.2.3, Eq. (5)].

    """
    if isinstance(new_replicates, bool) or not isinstance(new_replicates, int):
        raise TypeError("new_replicates must be an integer")
    if new_replicates < 1:
        raise ValueError("new_replicates must be at least 1")
    p, q = fit.n_channels, fit.n_inputs
    sigma0 = tuple(
        tuple(v / new_replicates for v in row) for row in fit.error_covariance
    )
    base = matrix_gain_inverse_prediction(
        fit.as_matrix_gain_fit(), y_new, sigma0, weights=weights
    )
    zero = tuple(tuple(0.0 for _ in range(q)) for _ in range(q))
    correction = zero
    if weights is None and p > q and fit.covariance_estimated:
        if fit.dof <= 0:
            raise ValueError("the covariance has too few degrees of freedom")
        u = matvec(base.weights, base.residual)
        s0u = matvec(sigma0, u)
        quad = math.fsum(a * b for a, b in zip(u, s0u, strict=True))
        v = tuple(
            tuple((sigma0[i][k] * quad + s0u[i] * s0u[k]) / fit.dof for k in range(p))
            for i in range(p)
        )
        m = base.reading_jacobian
        correction = _symmetric_part(matmul(matmul(m, v), transpose(m)))
    cov = tuple(
        tuple(a + b for a, b in zip(r1, r2, strict=True))
        for r1, r2 in zip(base.covariance, correction, strict=True)
    )
    return ReplicateGainInverse(
        x=base.x,
        covariance_plugin=base.covariance,
        correction=correction,
        covariance=cov,
        residual=base.residual,
        weights=base.weights,
        parameter_jacobian=base.parameter_jacobian,
        reading_jacobian=base.reading_jacobian,
        error_known=not fit.covariance_estimated,
        dof=fit.dof,
        new_replicates=new_replicates,
    )


@dataclass(frozen=True)
class PerStandardGainFit:
    """Generalised least-squares gain with a reading covariance per standard.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        offset: The offsets ``b``.
        covariance: Covariance ``I^-1`` of the stacked coefficients.
        information: ``I = sum_i Sigma_i^-1 kron (xt_i xt_i')``.
        covariances: The stated reading covariances ``Sigma_i``.
        error_covariance: Summary ``(mean_i Sigma_i^-1)^-1`` (the common
            covariance to which the fit reduces when all are equal).
        design_inverse: ``(X'X)^-1`` of the unweighted design.
        chi_square: ``sum r_i' Sigma_i^-1 r_i``.
        chi_square_dof: ``n p - p (q + 1)``.
        n: Number of standards.

    References:
        [EQ-MEAS-CAL-092].

    """

    gain: Matrix
    offset: Vector
    covariance: Matrix
    information: Matrix
    covariances: tuple[Matrix, ...]
    error_covariance: Matrix
    design_inverse: Matrix
    chi_square: float
    chi_square_dof: int
    n: int

    @property
    @_equation("EQ-MEAS-CAL-092")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-092]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-092")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-092]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @_equation("EQ-MEAS-CAL-092")
    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + b`` for a reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-092].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        gx = matvec(self.gain, xs)
        return tuple(g + b for g, b in zip(gx, self.offset, strict=True))

    @_equation("EQ-MEAS-CAL-092")
    def as_matrix_gain_fit(self) -> MatrixGainFit:
        """Return the fit as a :class:`MatrixGainFit` for the inverse step.

        Returns:
            A fit with the stated covariance (``error_known`` true) and
            ``dof`` equal to ``n - q - 1``.

        References:
            [EQ-MEAS-CAL-092].

        """
        return MatrixGainFit(
            gain=self.gain,
            offset=self.offset,
            covariance=self.covariance,
            error_covariance=self.error_covariance,
            error_known=True,
            design_inverse=self.design_inverse,
            n=self.n,
            dof=self.n - self.n_inputs - 1,
        )


@_equation("EQ-MEAS-CAL-092")
@_scientific_method(
    "uncertis.per_standard_gain_fit", operation="measurement.calibration.gls_gain_fit"
)
def per_standard_gain_fit(
    x: Sequence[object],
    y: Sequence[object],
    covariances: Sequence[Sequence[Sequence[float]]],
) -> PerStandardGainFit:
    """Fit ``y_i = G x_i + b + e_i`` with ``e_i ~ N(0, Sigma_i)`` by GLS.

    Writing ``xt_i = (x_i, 1)`` the normal equations of the stacked
    coefficients ``theta`` (channel after channel) are
    ``I theta = sum_i vec(Sigma_i^-1 y_i xt_i')`` with
    ``I = sum_i Sigma_i^-1 kron (xt_i xt_i')``, and ``cov(theta) = I^-1``
    [EQ-MEAS-CAL-092]. For equal ``Sigma_i`` this is the fit of
    :func:`~uncertis.measurement.matrix_gain_fit` with a stated covariance.

    Args:
        x: ``n`` exact reference vectors of ``q`` values.
        y: ``n`` reading vectors of ``p`` values.
        covariances: ``n`` positive-definite ``p`` by ``p`` reading
            covariances, one per standard.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, a covariance is not positive
            definite, or the design is singular.

    References:
        [EQ-MEAS-CAL-092].

    """
    xs = _rows(x, "x")
    ys = _rows(y, "y")
    if len(xs) != len(ys) or len(covariances) != len(xs):
        raise ValueError("x, y and covariances must have one entry per standard")
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    if n < q + 1:
        raise ValueError(f"at least {q + 1} reference standards are required")
    sigmas = tuple(_covariance(c, p, "covariances") for c in covariances)
    try:
        precisions = tuple(inverse_spd(s) for s in sigmas)
    except ValueError as exc:
        raise ValueError("every covariance must be positive definite") from exc
    design = _augment(xs)
    width = q + 1
    size = p * width
    info = _zeros(size, size)
    rhs = [0.0] * size
    for d, yi, prec in zip(design, ys, precisions, strict=True):
        py = matvec(prec, yi)
        for j in range(p):
            for k in range(width):
                rhs[j * width + k] += py[j] * d[k]
                for m in range(p):
                    for s in range(width):
                        info[j * width + k][m * width + s] += prec[j][m] * d[k] * d[s]
    info_m = _symmetric_part(_freeze(info))
    try:
        cov = inverse_spd(info_m)
        c_inv = inverse_spd(matmul(transpose(design), design))
    except ValueError as exc:
        raise ValueError("the reference vectors do not span the design") from exc
    theta = matvec(cov, tuple(rhs))
    coef = _coefficient_matrix(theta, p, width)
    chi = 0.0
    for d, yi, prec in zip(design, ys, precisions, strict=True):
        r = tuple(a - b for a, b in zip(yi, matvec(coef, d), strict=True))
        pr = matvec(prec, r)
        chi += math.fsum(a * b for a, b in zip(r, pr, strict=True))
    mean_prec = tuple(
        tuple(math.fsum(pr[j][m] for pr in precisions) / n for m in range(p))
        for j in range(p)
    )
    return PerStandardGainFit(
        gain=tuple(tuple(r[:q]) for r in coef),
        offset=tuple(r[q] for r in coef),
        covariance=_symmetric_part(cov),
        information=info_m,
        covariances=sigmas,
        error_covariance=inverse_spd(mean_prec),
        design_inverse=c_inv,
        chi_square=chi,
        chi_square_dof=n * p - size,
        n=n,
    )


@_equation("EQ-MEAS-CAL-060")
def _mean_vector(gain: Matrix, offset: Vector, point: Vector) -> Vector:
    """Return ``G x + b``.

    Args:
        gain: Gain matrix.
        offset: Offsets.
        point: Reference vector.

    Returns:
        The mean reading.

    References:
        [EQ-MEAS-CAL-060]. No other equation is evaluated.

    """
    return tuple(a + c for a, c in zip(matvec(gain, point), offset, strict=True))


@_equation("EQ-MEAS-CAL-093")
def _validate_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    true_x: Sequence[float],
    replications: int,
) -> tuple[Matrix, Vector, Matrix, Vector]:
    """Validate the arguments shared by the coverage studies.

    Args:
        gain: True gain matrix.
        offset: True offsets.
        design: Reference vectors of the calibration.
        true_x: The unknown ``x`` of the new reading.
        replications: Number of replications.

    Returns:
        The validated gain, offset, design and true ``x``.

    Raises:
        TypeError: If ``replications`` is not an integer.
        ValueError: If the shapes disagree or there are fewer than 20
            replications.

    References:
        [EQ-MEAS-CAL-093]. No mathematical equation is evaluated.

    """
    g = _rows(gain, "gain")
    p, q = len(g), len(g[0])
    b = _vector(offset, "offset")
    xs = _rows(design, "design")
    x0 = _vector(true_x, "true_x")
    if len(b) != p or len(x0) != q or len(xs[0]) != q:
        raise ValueError("gain, offset, design and true_x disagree in shape")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    return g, b, xs, x0


@_equation("EQ-MEAS-CAL-093")
def _sample_covariance(outer: list[list[float]], sums: list[float], r: int) -> Matrix:
    """Return the sample covariance from running sums.

    Args:
        outer: Sum of ``d d'``.
        sums: Sum of ``d``.
        r: Number of replications.

    Returns:
        The sample covariance with divisor ``r - 1``.

    References:
        [EQ-MEAS-CAL-093]. No other equation is evaluated.

    """
    q = len(sums)
    return tuple(
        tuple((outer[i][k] - sums[i] * sums[k] / r) / (r - 1) for k in range(q))
        for i in range(q)
    )


@dataclass(frozen=True)
class ReplicateGainCoverageStudy:
    """Seeded coverage of the joint region with an estimated covariance.

    Attributes:
        coverage_plugin: Share whose region, built with the plug-in
            covariance and the chi-square radius, contains the true ``x``.
        coverage_f_rule: The same for the plug-in covariance with the radius
            ``q F(q, nu)`` of
            :meth:`~uncertis.measurement.MatrixGainInverse.region_radius_squared`.
        coverage_corrected: The same for the covariance with the first-order
            term and the Hotelling radius.
        mcse_plugin: Monte Carlo standard error of ``coverage_plugin``.
        mcse_f_rule: Monte Carlo standard error of ``coverage_f_rule``.
        mcse_corrected: Monte Carlo standard error of ``coverage_corrected``.
        level: Nominal level.
        replications: Number of replications.
        dof: Degrees of freedom of the covariance estimate.
        mean_plugin_covariance: Mean plug-in covariance of ``x``.
        mean_corrected_covariance: Mean corrected covariance of ``x``.
        empirical_covariance: Sample covariance of ``x_hat - x_true``.

    References:
        [EQ-MEAS-CAL-093].

    """

    coverage_plugin: float
    coverage_f_rule: float
    coverage_corrected: float
    mcse_plugin: float
    mcse_f_rule: float
    mcse_corrected: float
    level: float
    replications: int
    dof: int
    mean_plugin_covariance: Matrix
    mean_corrected_covariance: Matrix
    empirical_covariance: Matrix


@_equation("EQ-MEAS-CAL-093")
@_scientific_method(
    "uncertis.replicate_gain_coverage_study",
    operation="measurement.calibration.gain_coverage_study",
)
def replicate_gain_coverage_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    counts: Sequence[int],
    true_x: Sequence[float],
    error_covariance: Sequence[Sequence[float]],
    *,
    new_replicates: int = 1,
    weights: Sequence[Sequence[float]] | None = None,
    estimator: str = "unbiased",
    level: float = 0.95,
    replications: int = 1000,
    seed: int | RandomStream | None = None,
) -> ReplicateGainCoverageStudy:
    """Simulate the coverage of the joint region with an estimated covariance.

    Each replication draws ``counts[i]`` readings of standard ``i`` from the
    stated model, fits :func:`replicate_gain_fit`, draws the mean of
    ``new_replicates`` readings at ``true_x`` and records whether three
    regions contain ``true_x``: the plug-in covariance with the chi-square
    radius, the same with the radius ``q F(q, nu)`` of the common-covariance
    model, and the corrected covariance with the Hotelling radius
    [EQ-MEAS-CAL-093].

    Args:
        gain: True ``p`` by ``q`` gain matrix.
        offset: True offsets.
        design: ``n`` reference vectors.
        counts: Replicates of every standard.
        true_x: The unknown ``x`` of the new reading.
        error_covariance: True reading covariance.
        new_replicates: Readings averaged in the new reading.
        weights: Optional weight matrix of the inversion.
        estimator: Covariance estimator of every fit.
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-093].

    """
    g, b, xs, x0 = _validate_study(gain, offset, design, true_x, replications)
    p, q = len(g), len(g[0])
    ms = tuple(counts)
    if len(ms) != len(xs) or any(
        isinstance(m, bool) or not isinstance(m, int) or m < 1 for m in ms
    ):
        raise ValueError("counts must hold one positive integer per standard")
    sig = _covariance(error_covariance, p, "error_covariance")
    rng = resolve_stream(seed).child("replicate-gain-coverage").generator()
    lf = cholesky_semidefinite(sig)
    lf0 = tuple(tuple(v / math.sqrt(new_replicates) for v in r) for r in lf)
    mean_rows = tuple(_mean_vector(g, b, row) for row in xs)
    mean_new = _mean_vector(g, b, x0)
    hits = [0, 0, 0]
    plug = [[0.0] * q for _ in range(q)]
    corr = [[0.0] * q for _ in range(q)]
    outer = [[0.0] * q for _ in range(q)]
    sums = [0.0] * q
    dof = 0
    for _ in range(replications):
        reps = tuple(
            tuple(
                tuple(
                    mu + e
                    for mu, e in zip(mean_rows[i], _gauss_vector(rng, lf), strict=True)
                )
                for _ in range(ms[i])
            )
            for i in range(len(xs))
        )
        fit = replicate_gain_fit(xs, reps, estimator=estimator)
        y0 = tuple(
            m + e for m, e in zip(mean_new, _gauss_vector(rng, lf0), strict=True)
        )
        inv = replicate_gain_inverse_prediction(
            fit, y0, new_replicates=new_replicates, weights=weights
        )
        dof = fit.dof
        base = matrix_gain_inverse_prediction(
            fit.as_matrix_gain_fit(),
            y0,
            tuple(tuple(v / new_replicates for v in r) for r in fit.error_covariance),
            weights=weights,
        )
        hits[0] += inv.contains(x0, level, corrected=False)
        hits[1] += base.contains(x0, level)
        hits[2] += inv.contains(x0, level, corrected=True)
        d = [a - c for a, c in zip(inv.x, x0, strict=True)]
        for i in range(q):
            sums[i] += d[i]
            for k in range(q):
                outer[i][k] += d[i] * d[k]
                plug[i][k] += inv.covariance_plugin[i][k]
                corr[i][k] += inv.covariance[i][k]
    r = replications
    shares = [h / r for h in hits]
    mcse = [math.sqrt(c * (1.0 - c) / r) for c in shares]
    return ReplicateGainCoverageStudy(
        coverage_plugin=shares[0],
        coverage_f_rule=shares[1],
        coverage_corrected=shares[2],
        mcse_plugin=mcse[0],
        mcse_f_rule=mcse[1],
        mcse_corrected=mcse[2],
        level=level,
        replications=r,
        dof=dof,
        mean_plugin_covariance=tuple(
            tuple(plug[i][k] / r for k in range(q)) for i in range(q)
        ),
        mean_corrected_covariance=tuple(
            tuple(corr[i][k] / r for k in range(q)) for i in range(q)
        ),
        empirical_covariance=_sample_covariance(outer, sums, r),
    )


@dataclass(frozen=True)
class PerStandardCoverageStudy:
    """Seeded coverage of the joint region with a covariance per standard.

    Attributes:
        coverage_gls: Share of regions of the generalised least-squares fit
            that contain the true ``x``.
        mcse_gls: Monte Carlo standard error of ``coverage_gls``.
        coverage_common: The same for the fit that assumes one common
            covariance estimated from the residuals.
        mcse_common: Monte Carlo standard error of ``coverage_common``.
        level: Nominal level.
        replications: Number of replications.
        mean_predicted_covariance_gls: Mean first-order covariance of ``x``
            from the generalised least-squares fit.
        mean_predicted_covariance_common: The same for the common-covariance
            fit.
        empirical_covariance_gls: Sample covariance of ``x_hat - x_true`` for
            the generalised least-squares fit.
        empirical_covariance_common: The same for the common-covariance fit.

    References:
        [EQ-MEAS-CAL-093].

    """

    coverage_gls: float
    mcse_gls: float
    coverage_common: float
    mcse_common: float
    level: float
    replications: int
    mean_predicted_covariance_gls: Matrix
    mean_predicted_covariance_common: Matrix
    empirical_covariance_gls: Matrix
    empirical_covariance_common: Matrix


@_equation("EQ-MEAS-CAL-093")
@_scientific_method(
    "uncertis.per_standard_coverage_study",
    operation="measurement.calibration.gain_coverage_study",
)
def per_standard_coverage_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    covariances: Sequence[Sequence[Sequence[float]]],
    true_x: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    replications: int = 1000,
    seed: int | RandomStream | None = None,
) -> PerStandardCoverageStudy:
    """Simulate the coverage with a different reading covariance per standard.

    Each replication draws one reading per standard with its own covariance,
    fits :func:`per_standard_gain_fit` and, on the same readings, the common
    covariance fit of :func:`~uncertis.measurement.matrix_gain_fit` with the
    covariance estimated from the residuals, draws a new reading at
    ``true_x`` and records whether each joint region contains ``true_x``
    [EQ-MEAS-CAL-093].

    Args:
        gain: True ``p`` by ``q`` gain matrix.
        offset: True offsets.
        design: ``n`` reference vectors.
        covariances: True reading covariance of every standard.
        true_x: The unknown ``x`` of the new reading.
        new_covariance: Covariance of the new reading.
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-093].

    """
    g, b, xs, x0 = _validate_study(gain, offset, design, true_x, replications)
    p, q = len(g), len(g[0])
    if len(covariances) != len(xs):
        raise ValueError("covariances must hold one matrix per standard")
    sigmas = tuple(_covariance(c, p, "covariances") for c in covariances)
    sig0 = _covariance(new_covariance, p, "new_covariance")
    rng = resolve_stream(seed).child("per-standard-coverage").generator()
    factors = tuple(cholesky_semidefinite(s) for s in sigmas)
    lf0 = cholesky_semidefinite(sig0)
    mean_rows = tuple(_mean_vector(g, b, row) for row in xs)
    mean_new = _mean_vector(g, b, x0)
    hits = [0, 0]
    pred = [[[0.0] * q for _ in range(q)] for _ in range(2)]
    outer = [[[0.0] * q for _ in range(q)] for _ in range(2)]
    sums = [[0.0] * q for _ in range(2)]
    for _ in range(replications):
        ys = tuple(
            tuple(m + e for m, e in zip(mean, _gauss_vector(rng, f), strict=True))
            for mean, f in zip(mean_rows, factors, strict=True)
        )
        y0 = tuple(
            m + e for m, e in zip(mean_new, _gauss_vector(rng, lf0), strict=True)
        )
        fits = (
            per_standard_gain_fit(xs, ys, sigmas).as_matrix_gain_fit(),
            matrix_gain_fit(xs, ys),
        )
        for slot, fit in enumerate(fits):
            inv = matrix_gain_inverse_prediction(fit, y0, sig0)
            hits[slot] += inv.contains(x0, level)
            d = [a - c for a, c in zip(inv.x, x0, strict=True)]
            for i in range(q):
                sums[slot][i] += d[i]
                for k in range(q):
                    outer[slot][i][k] += d[i] * d[k]
                    pred[slot][i][k] += inv.covariance[i][k]
    r = replications
    c0, c1 = hits[0] / r, hits[1] / r
    return PerStandardCoverageStudy(
        coverage_gls=c0,
        mcse_gls=math.sqrt(c0 * (1.0 - c0) / r),
        coverage_common=c1,
        mcse_common=math.sqrt(c1 * (1.0 - c1) / r),
        level=level,
        replications=r,
        mean_predicted_covariance_gls=tuple(
            tuple(pred[0][i][k] / r for k in range(q)) for i in range(q)
        ),
        mean_predicted_covariance_common=tuple(
            tuple(pred[1][i][k] / r for k in range(q)) for i in range(q)
        ),
        empirical_covariance_gls=_sample_covariance(outer[0], sums[0], r),
        empirical_covariance_common=_sample_covariance(outer[1], sums[1], r),
    )
