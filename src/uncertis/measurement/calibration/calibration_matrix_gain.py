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

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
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


@_equation("EQ-MEAS-CAL-060")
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


@_equation("EQ-MEAS-CAL-060")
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


@_equation("EQ-MEAS-CAL-060")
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


@_equation("EQ-MEAS-CAL-062")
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
        centre: The centre ``m`` of the reference values that the fit used,
            in the units of the data; empty when the fit was not built about
            a centre.
        centred_offset: The offsets at the centre, ``b_c = b + G m``, nearest
            double; empty when absent.
        centred_offset_error: ``b_c`` minus ``centred_offset``, so that the
            pair holds ``b_c`` to better than a double (the reading minus
            ``b_c`` can then be formed without cancellation); empty means
            zero.
        centred_covariance: Covariance of the stacked ``(G, b_c)``, laid out
            like ``covariance``, ``Sigma_e kron (X_c'X_c)^-1`` for the design
            ``(x - m, 1)``; empty when absent.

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
    centre: Vector = ()
    centred_offset: Vector = ()
    centred_offset_error: Vector = ()
    centred_covariance: Matrix = ()

    @property
    @_equation("EQ-MEAS-CAL-060")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-060")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @_equation("EQ-MEAS-CAL-060")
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


@_equation("EQ-MEAS-CAL-060")
def _exponent(values: Sequence[float]) -> int:
    """Return ``e`` such that the largest magnitude lies in ``[2^(e-1), 2^e)``.

    Args:
        values: Finite numbers.

    Returns:
        The binary exponent of the largest magnitude, ``0`` when every value
        is zero.

    References:
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

    """
    top = max(abs(v) for v in values)
    return math.frexp(top)[1] if top > 0.0 else 0


@_equation("EQ-MEAS-CAL-060")
def _centre_scale(
    values: Sequence[float],
) -> tuple[list[float], float, int, float, float]:
    """Return the deviations of a column from its mean in units of a power of two.

    The values are first scaled by an exact power of two so that the sum
    cannot overflow, the mean is the compensated sum divided by ``n`` and then
    corrected by the mean of the deviations, which removes the rounding of the
    first mean. The deviations are finally divided by an exact power of two so
    that the largest has magnitude in ``[0.5, 1)``. A common offset of the
    values therefore does not reach the deviations: the difference of a value
    and a mean close to it is exact or nearly so.

    Args:
        values: Finite numbers.

    Returns:
        The scaled deviations ``u``, the mean in units of the deviation scale
        (``mean / 2^e``), the exponent ``e`` with ``value = mean + 2^e u``,
        the anchor (the first mean, a double in the units of the data) and
        the lag (the correction to it in units of ``2^e``), so that the mean
        is ``anchor + 2^e lag`` with no rounding.

    References:
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

    """
    n = len(values)
    top = _exponent(values)
    unit = [math.ldexp(v, -top) for v in values]
    mean = math.fsum(unit) / n
    anchor = mean
    dev = [v - mean for v in unit]
    shift = math.fsum(dev) / n
    mean += shift
    dev = [d - shift for d in dev]
    low = _exponent(dev)
    return (
        [math.ldexp(d, -low) for d in dev],
        math.ldexp(mean, -low),
        top + low,
        math.ldexp(anchor, top),
        math.ldexp(shift, -low),
    )


@_equation("EQ-MEAS-CAL-060")
def _scaled(value: float, power: int, what: str) -> float:
    """Return ``value * 2^power`` or refuse when it is not a finite double.

    Args:
        value: Number computed in scaled units.
        power: Exponent that restores the unit of the data.
        what: Name of the quantity for the message.

    Returns:
        The product, exact up to the rounding of a subnormal result.

    Raises:
        ValueError: If the product exceeds the double range.

    References:
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

    """
    try:
        out = math.ldexp(value, power)
    except OverflowError:
        out = math.inf
    if not math.isfinite(out):
        raise ValueError(
            f"{what} is not representable as a finite double in the units of the data"
        )
    return out


@_equation("EQ-MEAS-CAL-060")
def _inverse_entry(value: float, power: int) -> float:
    """Return ``value * 2^power``, saturating at infinity beyond the double range.

    Args:
        value: Entry of ``(X'X)^-1`` in scaled units.
        power: Exponent that restores the unit of the data.

    Returns:
        The product; ``+-inf`` when the true entry exceeds the largest double.

    References:
        [EQ-MEAS-CAL-060]. No mathematical equation is evaluated.

    """
    try:
        return math.ldexp(value, power)
    except OverflowError:
        return math.copysign(math.inf, value)


@_equation("EQ-MEAS-CAL-061")
def _two_sum(a: float, b: float) -> tuple[float, float]:
    """Return ``(s, e)`` with ``s = fl(a + b)`` and ``a + b = s + e`` exactly.

    Args:
        a: First number.
        b: Second number.

    Returns:
        The rounded sum and its rounding error.

    References:
        [EQ-MEAS-CAL-061]. No mathematical equation is evaluated.

    """
    total = a + b
    bb = total - a
    return total, (a - (total - bb)) + (b - bb)


@_equation("EQ-MEAS-CAL-060")
def _augmented_inverse(c_inv: Matrix, mean: Vector, n: int) -> list[list[float]]:
    """Return ``(X'X)^-1`` of the design ``(x, 1)`` from the centred Gram inverse.

    With ``x = m + u`` and ``u`` of zero mean, ``X'X`` is block diagonal in
    ``(u, 1)`` and the design ``(x, 1)`` is ``(u, 1)`` times a unit lower
    triangular matrix that carries ``m``; the inverse is
    ``[[C^-1, -C^-1 m], [-m' C^-1, 1/n + m' C^-1 m]]`` with ``C = U'U``.

    Args:
        c_inv: Inverse of the centred Gram matrix ``U'U``.
        mean: The mean ``m`` in the units of the deviations.
        n: Number of standards.

    Returns:
        The ``(q + 1)`` by ``(q + 1)`` matrix in the same units.

    References:
        [EQ-MEAS-CAL-060]. No other equation is evaluated.

    """
    q = len(c_inv)
    cm = matvec(c_inv, mean)
    out = [
        [c_inv[a][b] if a < q and b < q else 0.0 for b in range(q + 1)]
        for a in range(q + 1)
    ]
    for a in range(q):
        out[a][q] = out[q][a] = -cm[a]
    out[q][q] = 1.0 / n + math.fsum(mean[a] * cm[a] for a in range(q))
    return out


@_equation("EQ-MEAS-CAL-060")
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


@_equation("EQ-MEAS-CAL-060")
@_scientific_method(
    "uncertis.matrix_gain_fit", operation="measurement.calibration.gain_fit"
)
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
    [EQ-MEAS-CAL-060]. The fit is computed on the deviations of every column
    of ``x`` and ``y`` from its mean, each divided by a power of two, and the
    results are brought back to the units of the data, so a common offset of
    a column does not reach the digits of the gain, of the residuals or of
    the gain block of the covariance, and a unit of any size is handled as
    long as the results are representable. A shift ``c`` of ``x`` changes the
    offset by ``-G c`` and the entries of ``covariance`` and ``design_inverse``
    that involve the offset; a shift of ``y`` changes only the offset.

    Args:
        x: ``n`` exact reference vectors of ``q`` values (scalars allowed
            for ``q = 1``).
        y: ``n`` reading vectors of ``p`` values (scalars allowed).
        error_covariance: Stated ``p`` by ``p`` covariance of the errors;
            estimated from the residuals when omitted (needs
            ``n >= q + 2``).

    Returns:
        The fit. An entry of ``design_inverse`` beyond the double range
        (reference values below about ``1e-154``) is returned as ``inf``
        with its sign.

    Raises:
        ValueError: If the data are invalid, too few, or the design is
            singular; or if the gain, the offset, the error covariance or
            the covariance is not representable as a finite double in the
            units of the data.

    References:
        [EQ-MEAS-CAL-060].

    """
    xs, ys = _split_standards(x, y)
    n, q, p = len(xs), len(xs[0]), len(ys[0])
    need = q + 1 if error_covariance is not None else q + 2
    if n < need:
        raise ValueError(f"at least {need} reference standards are required")
    xcols = [_centre_scale(col) for col in transpose(xs)]
    ycols = [_centre_scale(col) for col in transpose(ys)]
    ex = [c[2] for c in xcols] + [0]
    ey = [c[2] for c in ycols]
    xmean = [c[1] for c in xcols]
    u = tuple(tuple(xcols[k][0][i] for k in range(q)) for i in range(n))
    gram = tuple(
        tuple(math.fsum(u[i][a] * u[i][b] for i in range(n)) for b in range(q))
        for a in range(q)
    )
    try:
        c_inv = inverse_spd(gram)
    except ValueError as exc:
        raise ValueError("the reference vectors do not span the design") from exc
    coef = tuple(
        matvec(
            c_inv,
            tuple(math.fsum(u[i][a] * w[i] for i in range(n)) for a in range(q)),
        )
        for w, *_ in ycols
    )
    resid = tuple(
        tuple(
            w[i] - math.fsum(coef[j][a] * u[i][a] for a in range(q)) for i in range(n)
        )
        for j, (w, *_) in enumerate(ycols)
    )
    dof = n - q - 1
    if error_covariance is None:
        sigma_unit = tuple(
            tuple(
                math.fsum(resid[j][i] * resid[m][i] for i in range(n)) / dof
                for m in range(p)
            )
            for j in range(p)
        )
        sigma = tuple(
            tuple(
                _scaled(sigma_unit[j][m], ey[j] + ey[m], "the error covariance")
                for m in range(p)
            )
            for j in range(p)
        )
    else:
        sigma_unit = ()
        sigma = _covariance(error_covariance, p, "error_covariance")
    width = q + 1
    # (X'X)^-1 of the design (x, 1) in units where column k of x is its own
    # deviation scale: the gain block is the inverse of the centred Gram
    # matrix, the offset row carries the mean.
    unit_inv = _augmented_inverse(c_inv, tuple(xmean), n)
    c_orig = tuple(
        tuple(_inverse_entry(unit_inv[a][b], -(ex[a] + ex[b])) for b in range(width))
        for a in range(width)
    )
    offset = []
    for j, (_, ymean, *_) in enumerate(ycols):
        terms = [ymean] + [-coef[j][a] * xmean[a] for a in range(q)]
        offset.append(_scaled(math.fsum(terms), ey[j], "an offset"))

    def stacked(inv_unit: list[list[float]]) -> tuple[Vector, ...]:
        """Return ``Sigma_e kron (X'X)^-1`` in the units of the data.

        Args:
            inv_unit: ``(X'X)^-1`` in units of the deviations.

        Returns:
            The stacked covariance.

        References:
            [EQ-MEAS-CAL-060].

        """
        rows = []
        for j in range(p):
            for k in range(width):
                row = []
                for m in range(p):
                    for s in range(width):
                        power = -(ex[k] + ex[s])
                        if error_covariance is None:
                            power += ey[j] + ey[m]
                            unit_sigma = sigma_unit[j][m]
                        else:
                            unit_sigma = sigma[j][m]
                        row.append(
                            _scaled(unit_sigma * inv_unit[k][s], power, "a covariance")
                        )
                rows.append(tuple(row))
        return tuple(rows)

    cov_rows = stacked(unit_inv)
    lag_x = tuple(c[4] for c in xcols)
    centred_cov = stacked(_augmented_inverse(c_inv, lag_x, n))
    centred_hi, centred_lo = [], []
    for j in range(p):
        lag_y = ycols[j][4]
        delta = _scaled(
            math.fsum([lag_y] + [-coef[j][a] * lag_x[a] for a in range(q)]),
            ey[j],
            "a centred offset",
        )
        hi, lo = _two_sum(ycols[j][3], delta)
        centred_hi.append(hi)
        centred_lo.append(lo)
    gain = tuple(
        tuple(_scaled(coef[j][k], ey[j] - ex[k], "a gain") for k in range(q))
        for j in range(p)
    )
    return MatrixGainFit(
        gain=gain,
        offset=tuple(offset),
        covariance=cov_rows,
        error_covariance=sigma,
        error_known=error_covariance is not None,
        design_inverse=c_orig,
        n=n,
        dof=dof,
        centre=tuple(c[3] for c in xcols),
        centred_offset=tuple(centred_hi),
        centred_offset_error=tuple(centred_lo),
        centred_covariance=centred_cov,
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
    @_equation("EQ-MEAS-CAL-061")
    def u_x(self) -> Vector:
        """Return the standard uncertainties of the components of ``x``.

        References:
            [EQ-MEAS-CAL-061]. No other equation is evaluated.

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(len(self.x)))

    @_equation("EQ-MEAS-CAL-062")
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

    @_equation("EQ-MEAS-CAL-062")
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

    @_equation("EQ-MEAS-CAL-062")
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


@_equation("EQ-MEAS-CAL-061")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, Eq. (10)",
    review="equation_read",
    relation="background",
    note=(
        "A matching matrix-gain calibration inversion was not located in the guide. "
        "The locator names the GUM propagation law the code applies, read in the "
        "archived open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.matrix_gain_inverse_prediction",
    operation="measurement.calibration.inverse_prediction",
)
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
    otherwise. When the fit carries the centre ``m`` of its reference values
    (every fit of :func:`matrix_gain_fit` does), the estimate is computed
    about it: ``s = y0 - b_c`` with ``b_c = b + G m`` the offset at the centre
    (formed as a pair of doubles, so that ``y0 - b_c`` has no cancellation),
    ``x - m = A^-1 G'W s``, and the covariance uses ``xt = (x - m, 1)`` and
    the covariance of ``(G, b_c)``. The centre is a function of the exact
    reference values, so the covariance of ``x`` is that of ``x - m``, and a
    common offset of the reference values or of the readings does not reach
    its digits. ``parameter_jacobian`` is reported with respect to ``(G, b)``
    in either case. A fit without these fields is handled as before.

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
        [EQ-MEAS-CAL-061], [REF-JCGM-100-2008, Section 5.1.2, Eq. (10)].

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
    centred = (
        bool(fit.centred_covariance)
        and len(fit.centre) == q
        and len(fit.centred_offset) == p
    )
    if centred:
        low = fit.centred_offset_error or (0.0,) * p
        s = tuple(
            (a - b) - e for a, b, e in zip(y0, fit.centred_offset, low, strict=True)
        )
        cov_b = fit.centred_covariance
    else:
        s = tuple(a - b for a, b in zip(y0, fit.offset, strict=True))
        cov_b = fit.covariance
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
    cov_theta = matmul(matmul(jac, cov_b), transpose(jac))
    if centred:
        jac_gb = [list(row) for row in jac]
        for j in range(p):
            for k in range(q):
                for row in jac_gb:
                    row[j * width + k] += row[j * width + q] * fit.centre[k]
        jac = tuple(tuple(row) for row in jac_gb)
    cov_y = matmul(matmul(m, sigma0), transpose(m))
    cov = tuple(
        tuple(
            0.5 * (cov_theta[i][k] + cov_theta[k][i] + cov_y[i][k] + cov_y[k][i])
            for k in range(q)
        )
        for i in range(q)
    )
    if centred:
        x = tuple(a + b for a, b in zip(x, fit.centre, strict=True))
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


@_equation("EQ-MEAS-CAL-062")
@_scientific_method(
    "uncertis.matrix_gain_coverage_study",
    operation="measurement.calibration.gain_coverage_study",
)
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
