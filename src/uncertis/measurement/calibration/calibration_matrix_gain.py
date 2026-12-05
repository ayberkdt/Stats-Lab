"""Matrix-gain multichannel calibration and its inverse prediction.

A multichannel instrument with ``p`` indications responds to ``q`` quantities
through an uncertain gain matrix and offset,

    ``y = G x + b + e``,   ``e ~ N(0, Sigma_e)``,

with ``G`` a ``p`` by ``q`` matrix, ``b`` a vector of ``p`` offsets and ``Sigma_e`` the
covariance of the indications' errors. The scalar line of
:func:`~uncertis.measurement.calibration.calibration.ols_line` is the case
``p = q = 1``.

- :func:`matrix_gain_fit` estimates ``G`` and ``b`` from ``n`` reference
  standards (exact reference vectors ``x_i``, readings ``y_i``) by least
  squares, with the covariance ``Sigma_e kron (X'X)^-1`` of the stacked
  coefficients [EQ-MEAS-CAL-060]. The error covariance is stated or
  estimated from the residuals.
- :func:`matrix_gain_inverse_prediction` recovers an unknown ``x`` from a new
  reading by weighted least squares in ``G`` and ``b``, and returns its
  covariance including the uncertainty of ``G`` and ``b`` and of the new
  reading, by first-order propagation through the inverse
  [EQ-MEAS-CAL-061]. For one channel it equals
  :func:`~uncertis.measurement.calibration.calibration.inverse_prediction`
  [EQ-MEAS-CAL-063].
- :func:`matrix_gain_coverage_study` simulates the coverage of the joint
  ellipsoidal region of ``x`` [EQ-MEAS-CAL-062].

The formulas are derived here; no published source was read for them. The
module is standard library only and sits in layer 5.

References:
    [EQ-MEAS-CAL-060], [EQ-MEAS-CAL-061], [EQ-MEAS-CAL-062],
    [EQ-MEAS-CAL-063], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    inverse_spd,
    matmul,
    matvec,
    transpose,
)
from uncertis.stats.distributions import ChiSquare, FisherF

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]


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
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(v, name=name) for v in values)
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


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
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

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


def _covariance(values: Sequence[Sequence[float]], size: int, name: str) -> Matrix:
    """Return a symmetric matrix of the stated size.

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
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

    """
    rows = _rows(values, name)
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


def _gauss_vector(rng: random.Random, factor: Matrix) -> Vector:
    """Return ``L z`` for standard normal ``z`` and a lower factor ``L``.

    Args:
        rng: A ``random.Random`` instance.
        factor: Lower triangular square root of a covariance.

    Returns:
        A draw with covariance ``L L'``.

    References:
        [EQ-MEAS-CAL-062]. No other equation is evaluated.

    """
    z = tuple(rng.gauss(0.0, 1.0) for _ in range(len(factor)))
    return tuple(
        math.fsum(factor[i][k] * z[k] for k in range(i + 1)) for i in range(len(z))
    )


@dataclass(frozen=True)
class MatrixGainFit:
    """Least-squares gain matrix and offset with their joint covariance.

    The stacked coefficient vector orders the ``p`` channels one after the
    other, each as its ``q`` gains followed by its offset, so the entry of
    channel ``j`` and column ``k`` (``k = q`` the offset) is at ``j (q + 1) + k``.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        offset: The offsets ``b``.
        covariance: Covariance of the stacked coefficients,
            ``Sigma_e kron (X'X)^-1``.
        error_covariance: ``Sigma_e``, stated or estimated from the residuals.
        error_known: Whether ``Sigma_e`` was stated.
        design_inverse: ``(X'X)^-1`` for the augmented design ``(x, 1)``.
        n: Number of reference standards.
        dof: ``n - q - 1``.

    References:
        [EQ-MEAS-CAL-060].

    """

    gain: Matrix
    offset: Vector
    covariance: Matrix
    error_covariance: Matrix
    error_known: bool
    design_inverse: Matrix
    n: int
    dof: int

    @property
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + b`` for a reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-060].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        gx = matvec(self.gain, xs)
        return tuple(g + b for g, b in zip(gx, self.offset, strict=True))


def _split_standards(x: Sequence[object], y: Sequence[object]) -> tuple[Matrix, Matrix]:
    """Validate the reference vectors and the readings.

    Args:
        x: ``n`` reference vectors (scalars when there is one quantity).
        y: ``n`` reading vectors (scalars when there is one channel).

    Returns:
        The reference matrix and the reading matrix.

    Raises:
        ValueError: If the counts differ.

    References:
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

    """
    xs = _rows(x, "x")
    ys = _rows(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same number of standards")
    return xs, ys


def matrix_gain_fit(
    x: Sequence[object],
    y: Sequence[object],
    *,
    error_covariance: Sequence[Sequence[float]] | None = None,
) -> MatrixGainFit:
    """Fit ``y = G x + b`` to reference standards by least squares.

    With the augmented design rows ``(x_i', 1)`` collected in ``X`` the
    coefficients are ``B = [G b] = Y' X (X'X)^-1`` (every channel on its own
    ordinary least squares, which is also the generalised least-squares
    solution for a common design) and
    ``cov(vec B) = Sigma_e kron (X'X)^-1``. Without a stated ``Sigma_e`` it
    is estimated by ``R'R / (n - q - 1)`` from the residual matrix ``R``
    [EQ-MEAS-CAL-060].

    Args:
        x: ``n`` exact reference vectors of ``q`` values (scalars allowed
            for ``q = 1``).
        y: ``n`` reading vectors of ``p`` values (scalars allowed).
        error_covariance: Stated ``p`` by ``p`` covariance of the errors;
            estimated from the residuals when omitted (needs
            ``n >= q + 2``).

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, too few, or the design is
            singular.

    References:
        [EQ-MEAS-CAL-060].

    """
    xs, ys = _split_standards(x, y)
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    need = q + 1 if error_covariance is not None else q + 2
    if n < need:
        raise ValueError(f"at least {need} reference standards are required")
    design = tuple(tuple(row) + (1.0,) for row in xs)
    dt = transpose(design)
    gram = matmul(dt, design)
    try:
        c_inv = inverse_spd(gram)
    except ValueError as exc:
        raise ValueError("the reference vectors do not span the design") from exc
    ycols = transpose(ys)
    coef = tuple(matvec(c_inv, matvec(dt, col)) for col in ycols)
    fitted = tuple(matvec(design, c) for c in coef)
    resid = tuple(tuple(ycols[j][i] - fitted[j][i] for i in range(n)) for j in range(p))
    dof = n - q - 1
    if error_covariance is None:
        sigma = tuple(
            tuple(
                math.fsum(resid[j][i] * resid[m][i] for i in range(n)) / dof
                for m in range(p)
            )
            for j in range(p)
        )
    else:
        sigma = _covariance(error_covariance, p, "error_covariance")
    width = q + 1
    cov = tuple(
        tuple(sigma[j][m] * c_inv[k][s] for m in range(p) for s in range(width))
        for j in range(p)
        for k in range(width)
    )
    return MatrixGainFit(
        gain=tuple(tuple(c[:q]) for c in coef),
        offset=tuple(c[q] for c in coef),
        covariance=cov,
        error_covariance=sigma,
        error_known=error_covariance is not None,
        design_inverse=c_inv,
        n=n,
        dof=dof,
    )


@dataclass(frozen=True)
class MatrixGainInverse:
    """Inverse prediction of ``x`` from a new multichannel reading.

    Attributes:
        x: The estimate ``(G'WG)^-1 G'W (y0 - b)``.
        covariance: Covariance of the estimate, including the uncertainty of
            ``G`` and ``b`` and of the new reading.
        parameter_jacobian: ``dx / d(stacked coefficients)``, ``q`` by
            ``p (q + 1)``.
        reading_jacobian: ``dx / dy0 = (G'WG)^-1 G'W``, ``q`` by ``p``.
        residual: ``y0 - b - G x``; zero when ``p = q``.
        weights: The weight matrix ``W`` used.
        error_known: Whether the fit had a stated error covariance.
        dof: Degrees of freedom of the fit.

    References:
        [EQ-MEAS-CAL-061], [EQ-MEAS-CAL-062].

    """

    x: Vector
    covariance: Matrix
    parameter_jacobian: Matrix
    reading_jacobian: Matrix
    residual: Vector
    weights: Matrix
    error_known: bool
    dof: int

    @property
    def u_x(self) -> Vector:
        """Return the standard uncertainties of the components of ``x``.

        References:
            [EQ-MEAS-CAL-061]. No other equation is evaluated.

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(len(self.x)))

    def mahalanobis_squared(self, x_true: Sequence[float]) -> float:
        """Return ``(x - x_hat)' C^-1 (x - x_hat)`` for a candidate ``x``.

        Args:
            x_true: Candidate vector of ``q`` values.

        Returns:
            The squared Mahalanobis distance.

        Raises:
            ValueError: If the length is wrong or the covariance is singular.

        References:
            [EQ-MEAS-CAL-062].

        """
        xt = _vector(x_true, "x_true")
        if len(xt) != len(self.x):
            raise ValueError("x_true must have one value per input")
        d = tuple(a - b for a, b in zip(xt, self.x, strict=True))
        prec = inverse_spd(self.covariance)
        pd = matvec(prec, d)
        return math.fsum(a * b for a, b in zip(d, pd, strict=True))

    def region_radius_squared(self, level: float = 0.95) -> float:
        """Return the squared radius of the joint region at a level.

        The region is the ellipsoid ``(x - x_hat)' C^-1 (x - x_hat) <= c``
        with ``c`` the chi-square quantile with ``q`` degrees of freedom when
        the error covariance was stated and ``q`` times the F quantile with
        ``(q, dof)`` degrees of freedom when it was estimated (a
        small-sample rule that is conservative in the simulated case, not
        an exact result) [EQ-MEAS-CAL-062].

        Args:
            level: Coverage level in ``(0, 1)``.

        Returns:
            The squared radius ``c``.

        Raises:
            ValueError: If the level is not in ``(0, 1)``.

        References:
            [EQ-MEAS-CAL-062].

        """
        lv = require_finite_real(level, name="level")
        if not 0.0 < lv < 1.0:
            raise ValueError("level must be in (0, 1)")
        q = len(self.x)
        if self.error_known or self.dof <= 0:
            return float(ChiSquare(q).quantile(lv))
        return q * float(FisherF(q, self.dof).quantile(lv))

    def contains(self, x_true: Sequence[float], level: float = 0.95) -> bool:
        """Return whether a candidate ``x`` lies in the joint region.

        Args:
            x_true: Candidate vector.
            level: Coverage level in ``(0, 1)``.

        Returns:
            ``True`` when the squared distance is at most the radius.

        References:
            [EQ-MEAS-CAL-062].

        """
        return self.mahalanobis_squared(x_true) <= self.region_radius_squared(level)


def matrix_gain_inverse_prediction(
    fit: MatrixGainFit,
    y_new: Sequence[float],
    new_covariance: Sequence[Sequence[float]],
    *,
    weights: Sequence[Sequence[float]] | None = None,
) -> MatrixGainInverse:
    """Invert a matrix-gain calibration for a new reading.

    ``x = A^-1 G'W s`` with ``s = y0 - b`` and ``A = G'WG``. To first order
    in the errors of ``G``, ``b`` and ``y0``, with ``r = s - G x`` and
    ``xt = (x, 1)``,
    ``dx/dB_jk = A^-1 ([k < q] e_k (W r)_j - (G'W)_{.j} xt_k)``,
    ``dx/dy0 = A^-1 G'W`` and
    ``cov(x) = J cov(vec B) J' + M Sigma_0 M'`` with ``M = A^-1 G'W``
    [EQ-MEAS-CAL-061]. For ``p = q`` the weights do not matter and ``r = 0``.
    The default weight is the identity for ``p = q`` and ``Sigma_0^-1``
    otherwise.

    Args:
        fit: The calibration fit.
        y_new: The new reading, ``p`` values.
        new_covariance: ``p`` by ``p`` covariance of the new reading,
            independent of the calibration.
        weights: Optional symmetric positive-definite ``p`` by ``p`` weight
            matrix of the weighted least-squares inversion.

    Returns:
        The estimate, its covariance and the Jacobians.

    Raises:
        ValueError: If the shapes disagree, ``G`` has less than full column
            rank, or the weights are not positive definite.

    References:
        [EQ-MEAS-CAL-061], [REF-JCGM-100-2008].

    """
    p, q = fit.n_channels, fit.n_inputs
    y0 = _vector(y_new, "y_new")
    if len(y0) != p:
        raise ValueError("y_new must have one value per channel")
    sigma0 = _covariance(new_covariance, p, "new_covariance")
    if weights is not None:
        w = _covariance(weights, p, "weights")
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
    g = fit.gain
    gw = matmul(transpose(g), w)
    try:
        a_inv = inverse_spd(matmul(gw, g))
    except ValueError as exc:
        raise ValueError("the gain matrix must have full column rank") from exc
    s = tuple(a - b for a, b in zip(y0, fit.offset, strict=True))
    x = matvec(a_inv, matvec(gw, s))
    gx = matvec(g, x)
    resid = tuple(a - b for a, b in zip(s, gx, strict=True))
    wr = matvec(w, resid)
    xt = x + (1.0,)
    m = matmul(a_inv, gw)
    width = q + 1
    cols: list[Vector] = []
    for j in range(p):
        for k in range(width):
            v = [-gw[i][j] * xt[k] for i in range(q)]
            if k < q:
                v[k] += wr[j]
            cols.append(matvec(a_inv, tuple(v)))
    jac = transpose(tuple(cols))
    cov_theta = matmul(matmul(jac, fit.covariance), transpose(jac))
    cov_y = matmul(matmul(m, sigma0), transpose(m))
    cov = tuple(
        tuple(
            0.5 * (cov_theta[i][k] + cov_theta[k][i] + cov_y[i][k] + cov_y[k][i])
            for k in range(q)
        )
        for i in range(q)
    )
    return MatrixGainInverse(
        x=x,
        covariance=cov,
        parameter_jacobian=jac,
        reading_jacobian=m,
        residual=resid,
        weights=w,
        error_known=fit.error_known,
        dof=fit.dof,
    )


@dataclass(frozen=True)
class MatrixGainCoverageStudy:
    """Seeded coverage of the joint region of the inverse prediction.

    Attributes:
        coverage: Share of replications whose region contains the true ``x``.
        mcse: Monte Carlo standard error ``sqrt(c (1 - c) / R)``.
        level: Nominal level.
        replications: Number of replications.
        mean_predicted_covariance: Mean of the first-order covariances.
        empirical_covariance: Sample covariance of ``x_hat - x_true``.
        error_known: Whether the error covariance was stated in each fit.

    References:
        [EQ-MEAS-CAL-062].

    """

    coverage: float
    mcse: float
    level: float
    replications: int
    mean_predicted_covariance: Matrix
    empirical_covariance: Matrix
    error_known: bool


def matrix_gain_coverage_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    true_x: Sequence[float],
    error_covariance: Sequence[Sequence[float]],
    new_covariance: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    replications: int = 1000,
    estimate_error: bool = False,
    seed: int | RandomStream | None = None,
) -> MatrixGainCoverageStudy:
    """Simulate the coverage of the joint region of the inverse prediction.

    Each replication draws readings of the reference standards ``design``
    from the stated model, fits the calibration (with ``Sigma_e`` stated or,
    with ``estimate_error``, estimated), draws a new reading at ``true_x``
    and records whether the region of
    :meth:`MatrixGainInverse.region_radius_squared` contains ``true_x``
    [EQ-MEAS-CAL-062].

    Args:
        gain: True ``p`` by ``q`` gain matrix.
        offset: True offsets.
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
        [EQ-MEAS-CAL-062].

    """
    g = _rows(gain, "gain")
    p, q = len(g), len(g[0])
    b = _vector(offset, "offset")
    xs = _rows(design, "design")
    x0 = _vector(true_x, "true_x")
    if len(b) != p or len(x0) != q or len(xs[0]) != q:
        raise ValueError("gain, offset, design and true_x disagree in shape")
    sig = _covariance(error_covariance, p, "error_covariance")
    sig0 = _covariance(new_covariance, p, "new_covariance")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    rng = resolve_stream(seed).child("matrix-gain-coverage").generator()
    lf, lf0 = cholesky_semidefinite(sig), cholesky_semidefinite(sig0)
    mean_rows = tuple(
        tuple(a + c for a, c in zip(matvec(g, row), b, strict=True)) for row in xs
    )
    mean_new = tuple(a + c for a, c in zip(matvec(g, x0), b, strict=True))
    hits = 0
    pred = [[0.0] * q for _ in range(q)]
    outer = [[0.0] * q for _ in range(q)]
    sums = [0.0] * q
    for _ in range(replications):
        ys = tuple(
            tuple(m + e for m, e in zip(row, _gauss_vector(rng, lf), strict=True))
            for row in mean_rows
        )
        fit = matrix_gain_fit(xs, ys, error_covariance=None if estimate_error else sig)
        y0 = tuple(
            m + e for m, e in zip(mean_new, _gauss_vector(rng, lf0), strict=True)
        )
        inv = matrix_gain_inverse_prediction(fit, y0, sig0)
        if inv.contains(x0, level):
            hits += 1
        d = [a - c for a, c in zip(inv.x, x0, strict=True)]
        for i in range(q):
            sums[i] += d[i]
            for k in range(q):
                outer[i][k] += d[i] * d[k]
                pred[i][k] += inv.covariance[i][k]
    r = replications
    emp = tuple(
        tuple((outer[i][k] - sums[i] * sums[k] / r) / (r - 1) for k in range(q))
        for i in range(q)
    )
    cov_hat = hits / r
    return MatrixGainCoverageStudy(
        coverage=cov_hat,
        mcse=math.sqrt(cov_hat * (1.0 - cov_hat) / r),
        level=level,
        replications=r,
        mean_predicted_covariance=tuple(
            tuple(pred[i][k] / r for k in range(q)) for i in range(q)
        ),
        empirical_covariance=emp,
        error_known=not estimate_error,
    )
