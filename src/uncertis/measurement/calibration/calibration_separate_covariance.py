"""Matrix-gain calibration with an error covariance estimated for each standard.

The model of :mod:`uncertis.measurement.calibration.calibration_matrix_gain` is
``y = G x + b + e`` with one error covariance for every reading. Here standard ``j``
(reference vector ``x_j``) has its own covariance ``Sigma_j`` and is read ``r_j`` times.
The replicates give the mean ``ybar_j`` (with covariance ``Sigma_j / r_j``) and the
sample covariance ``S_j`` of one reading (divisor ``r_j - 1``). The neighbouring module
:mod:`uncertis.measurement.calibration.calibration_gain_readings` fits stated
per-standard covariances (``per_standard_gain_fit``) and a common covariance estimated
from replicates (``replicate_gain_fit``). Two of the three weightings here repeat those
fits: ``covariances=`` reproduces ``per_standard_gain_fit`` on the means with
covariances ``Sigma_j / r_j`` (checked at 1e-12), and ``pool=True`` reproduces
``replicate_gain_fit(..., estimator="pooled")`` (checked at 1e-12; 4e-16 in a review
run). For a pooled fit, prefer ``replicate_gain_inverse_prediction`` of that module for
the inverse
prediction: it has the ``N - n`` degrees of freedom and the first-order term of
the estimated weight, while the inverse prediction here uses a chi-square
reference with ``dof`` 0. What is new here is the default weighting, a
covariance *estimated* for each standard from its own replicates, with the
consequences for the stated covariance measured below.

- :func:`separate_covariance_fit` fits ``G`` and ``b`` by generalized least
  squares on the standard means with the weights ``(S_j / r_j)^-1``
  [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111]. The weights are *estimated*, so this
  is a feasible generalized least squares. The returned coefficient
  covariance ``(sum_j Z_j' W_j Z_j)^-1`` is the one that treats the weights as
  known. It understates the true variance of the estimate when the
  ``r_j`` are small (measured below); no analytic finite-sample correction is
  derived here (a parametric bootstrap of the variance is in
  :mod:`uncertis.measurement.calibration.calibration_separate_bootstrap`). Options:
  stated covariances (then the weights are known and the covariance is exact
  for the model), and pooling of the ``S_j``.
- :func:`equal_covariance_test` tests that the ``Sigma_j`` are equal, so that
  pooling is allowed [EQ-MEAS-CAL-113].
- :func:`separate_gain_inverse_prediction` recovers ``x`` from a new reading
  (or the mean of ``m`` new readings with a stated or estimated covariance)
  with the implicit-function covariance of
  :func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_inverse_prediction`
  [EQ-MEAS-CAL-112].
- :func:`separate_covariance_coverage_study` simulates the coverage of the
  Wald region of the coefficients and of the region of the inverse prediction,
  and the ratio of the empirical to the stated variance, for known, estimated
  and pooled weights [EQ-MEAS-CAL-114].

What is derived and what is not. The weighted least-squares solution and its
covariance (known weights), the weights ``r_j S_j^-1``, the inverse-prediction
inputs and the study are derived here. The multivariate-normal facts used
(sample mean and sample covariance of normal replicates are independent, the
mean of a standard is normal with covariance ``Sigma_j / r_j``)
are classical and were not read from a source. No source was read for this
module. The test of equal covariances uses the statistic ``M`` in the
likelihood-ratio form written with the unbiased covariances (divisors
``r_j - 1``); it is not the exact likelihood ratio, and this form is classical
and was not read. Its Monte Carlo null law and the affine-invariance argument
for it are derived here: the law is simulated, not taken from a reference
distribution; the level of the resulting test at the small sample sizes tried
was measured by simulation and is stated in the ADR, not assumed.

Refusals. A standard whose ``S_j`` is not positive definite is refused. Fewer
than ``p + 1`` replicates (``r_j - 1 < p``) always give a singular ``S_j``,
and the message says so. Numerical singularity is decided by the Cholesky
pivots of ``S_j``: a pivot whose square is at most ``1e-12`` times the
corresponding variance (``1 - R^2`` of the regression of that channel on the
earlier ones) makes the matrix singular. NaN, infinite and ragged inputs and
inputs whose sums overflow are refused with ``ValueError``.

Tests check: the equal-covariance case against
:func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_fit`
(relative 1e-12), noise-free recovery of ``G`` and ``b``, the coefficients
and the covariance against a dense solve written in the test, the
coverage of the stated covariance with known weights (anchored to the nominal
level within a few Monte Carlo standard errors), the understatement with
estimated weights (a regression guard of the simulation, not a theorem), the
uniformity of the equal-covariance p-value, and the inverse prediction
against central differences of an independent solver.

References:
    [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111], [EQ-MEAS-CAL-112],
    [EQ-MEAS-CAL-113], [EQ-MEAS-CAL-114], [EQ-MEAS-CAL-060],
    [EQ-MEAS-CAL-061], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.measurement.calibration.calibration_matrix_gain import (
    MatrixGainFit,
    MatrixGainInverse,
    matrix_gain_inverse_prediction,
)
from uncertis.numerics.linalg import (
    cholesky,
    cholesky_semidefinite,
    inverse_spd,
    matvec,
)
from uncertis.stats.distributions import ChiSquare

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

_PIVOT_RATIO = 1e-12
_SCALE_MESSAGE = (
    "the readings are too large for their sums of squares to be finite: "
    "a scale or overflow problem, rescale the readings"
)


@_equation("EQ-MEAS-CAL-110")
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
        [EQ-MEAS-CAL-110]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(v, name=name) for v in values)
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


@_equation("EQ-MEAS-CAL-110")
def _rows(values: Sequence[object], name: str) -> Matrix:
    """Return rows of finite floats; scalars are rows of one column.

    Args:
        values: Rows (sequences) or scalars.
        name: Field name used in error messages.

    Returns:
        A rectangular matrix as nested tuples.

    Raises:
        ValueError: If the rows are empty, ragged or not finite.

    References:
        [EQ-MEAS-CAL-110]. No mathematical equation is evaluated.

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


@_equation("EQ-MEAS-CAL-110")
def _symmetric(values: Sequence[Sequence[float]], size: int, name: str) -> Matrix:
    """Return a symmetric matrix of the stated order.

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
        [EQ-MEAS-CAL-110]. No mathematical equation is evaluated.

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


@_equation("EQ-MEAS-CAL-114")
def _gauss_vector(rng: random.Random, factor: Matrix) -> Vector:
    """Return ``L z`` for standard normal ``z`` and a lower factor ``L``.

    Args:
        rng: A ``random.Random`` instance.
        factor: Lower triangular square root of a covariance.

    Returns:
        A draw with covariance ``L L'``.

    References:
        [EQ-MEAS-CAL-114]. No other equation is evaluated.

    """
    z = tuple(rng.gauss(0.0, 1.0) for _ in range(len(factor)))
    return tuple(
        math.fsum(factor[i][k] * z[k] for k in range(i + 1)) for i in range(len(z))
    )


@_equation("EQ-MEAS-CAL-110")
def _checked_factor(matrix: Matrix, label: str) -> Matrix:
    """Return the Cholesky factor of a covariance or refuse it as singular.

    The matrix is refused when it is not positive definite or when, for some
    channel, the squared Cholesky pivot is at most ``1e-12`` times that
    channel's variance (a scale-free test of near singularity).

    Args:
        matrix: Candidate covariance.
        label: Name used in the message.

    Returns:
        The lower Cholesky factor.

    Raises:
        ValueError: If the matrix is singular by the rule above.

    References:
        [EQ-MEAS-CAL-110].

    """
    try:
        lower = cholesky(matrix)
    except ValueError as exc:
        raise ValueError(f"{label} is singular or not positive definite") from exc
    for i in range(len(matrix)):
        if lower[i][i] ** 2 <= _PIVOT_RATIO * matrix[i][i]:
            raise ValueError(
                f"{label} is numerically singular (squared Cholesky pivot "
                f"{i} at most {_PIVOT_RATIO:g} times its variance)"
            )
    return lower


@_equation("EQ-MEAS-CAL-110")
def _mean_and_scatter(rows: Matrix) -> tuple[Vector, Matrix]:
    """Return the mean and the sum of squares and products of replicates.

    Args:
        rows: ``r`` readings of ``p`` channels.

    Returns:
        The mean ``ybar`` and ``sum (y - ybar)(y - ybar)'``.

    References:
        [EQ-MEAS-CAL-110].

    """
    r, p = len(rows), len(rows[0])
    try:
        mean = tuple(math.fsum(row[c] for row in rows) / r for c in range(p))
        scatter = tuple(
            tuple(
                math.fsum((row[a] - mean[a]) * (row[b] - mean[b]) for row in rows)
                for b in range(p)
            )
            for a in range(p)
        )
    except OverflowError as exc:
        raise ValueError(_SCALE_MESSAGE) from exc
    if not (_all_finite(scatter) and all(math.isfinite(m) for m in mean)):
        raise ValueError(_SCALE_MESSAGE)
    return mean, scatter


@_equation("EQ-MEAS-CAL-110")
def _all_finite(*groups: Sequence[Sequence[float]]) -> bool:
    """Return whether every entry of the matrices is finite.

    Args:
        *groups: Matrices as sequences of rows.

    Returns:
        ``True`` when all entries are finite.

    References:
        [EQ-MEAS-CAL-110]. No mathematical equation is evaluated.

    """
    return all(math.isfinite(v) for g in groups for row in g for v in row)


@_equation("EQ-MEAS-CAL-111")
def _flatten(gain: Matrix, offset: Vector) -> Vector:
    """Stack the channels, each as its gains followed by its offset.

    Args:
        gain: ``p`` by ``q`` gain matrix.
        offset: ``p`` offsets.

    Returns:
        The stacked coefficient vector of length ``p (q + 1)``.

    References:
        [EQ-MEAS-CAL-111]. No mathematical equation is evaluated.

    """
    out: list[float] = []
    for row, b in zip(gain, offset, strict=True):
        out.extend(row)
        out.append(b)
    return tuple(out)


@dataclass(frozen=True)
class SeparateCovarianceFit:
    """Gain and offset fitted with a covariance for each standard.

    The stacked coefficient vector orders the ``p`` channels one after the
    other, each as its ``q`` gains followed by its offset, as in
    :class:`~uncertis.measurement.calibration.calibration_matrix_gain.MatrixGainFit`.

    Attributes:
        gain: The ``p`` by ``q`` gain matrix ``G``.
        offset: The offsets ``b``.
        covariance: ``(sum Z' W Z)^-1``, the covariance that treats the
            weights as known. With estimated weights it understates the true
            variance.
        information: ``sum Z' W Z``, the inverse of ``covariance``.
        weighting: ``"separate"`` (weights from each ``S_j``), ``"pooled"``
            (weights from the pooled ``S``) or ``"known"`` (stated
            covariances).
        weights_estimated: ``True`` unless the covariances were stated.
        mean_covariances: The ``p`` by ``p`` covariance of each standard mean
            used in the weights, ``Sigma_j / r_j`` (estimated or stated).
        sample_covariances: The covariance of one reading of each standard
            used (``S_j``, the pooled ``S`` repeated, or the stated one).
        replicates: ``r_j`` of each standard.
        means: The mean reading of each standard.
        n: Number of standards.

    References:
        [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111].

    """

    gain: Matrix
    offset: Vector
    covariance: Matrix
    information: Matrix
    weighting: str
    weights_estimated: bool
    mean_covariances: tuple[Matrix, ...]
    sample_covariances: tuple[Matrix, ...]
    replicates: tuple[int, ...]
    means: Matrix
    n: int

    @property
    @_equation("EQ-MEAS-CAL-111")
    def n_channels(self) -> int:
        """Return the number of indications ``p``.

        References:
            [EQ-MEAS-CAL-111]. No mathematical equation is evaluated.

        """
        return len(self.gain)

    @property
    @_equation("EQ-MEAS-CAL-111")
    def n_inputs(self) -> int:
        """Return the number of quantities ``q``.

        References:
            [EQ-MEAS-CAL-111]. No mathematical equation is evaluated.

        """
        return len(self.gain[0])

    @_equation("EQ-MEAS-CAL-111")
    def predict(self, x: Sequence[float]) -> Vector:
        """Return the indications ``G x + b`` for a reference vector.

        Args:
            x: Reference vector of ``q`` values.

        Returns:
            The ``p`` fitted indications.

        Raises:
            ValueError: If ``x`` has the wrong length.

        References:
            [EQ-MEAS-CAL-111].

        """
        xs = _vector(x, "x")
        if len(xs) != self.n_inputs:
            raise ValueError("x must have one value per input")
        gx = matvec(self.gain, xs)
        return tuple(g + b for g, b in zip(gx, self.offset, strict=True))


@_equation("EQ-MEAS-CAL-110")
def _read_standards(
    x: Sequence[object], readings: Sequence[Sequence[object]]
) -> tuple[Matrix, tuple[Matrix, ...]]:
    """Validate the reference vectors and the replicate readings.

    Args:
        x: ``n`` reference vectors (scalars for ``q = 1``).
        readings: For each standard, its replicate readings (each a vector of
            ``p`` values, or a scalar for ``p = 1``).

    Returns:
        The reference matrix and the readings of every standard.

    Raises:
        ValueError: If the counts differ, the readings are ragged or not
            finite, or a standard has no reading.

    References:
        [EQ-MEAS-CAL-110]. No mathematical equation is evaluated.

    """
    xs = _rows(x, "x")
    if len(readings) != len(xs):
        raise ValueError("x and readings must have the same number of standards")
    groups = tuple(_rows(item, "readings") for item in readings)
    width = len(groups[0][0])
    if any(len(g[0]) != width for g in groups):
        raise ValueError("every reading must have the same number of channels")
    return xs, groups


@_equation("EQ-MEAS-CAL-110")
def _pooled(
    groups: Sequence[Matrix], scatters: Sequence[Matrix], label: str
) -> tuple[Matrix, Matrix]:
    """Return the pooled covariance and its factor.

    Args:
        groups: Replicates of each standard.
        scatters: Sum of squares and products of each standard.
        label: Name used in a refusal.

    Returns:
        The pooled covariance ``sum (r_j - 1) S_j / sum (r_j - 1)`` and its
        Cholesky factor.

    References:
        [EQ-MEAS-CAL-110].

    """
    p = len(scatters[0])
    nu = sum(len(g) - 1 for g in groups)
    pooled = tuple(
        tuple(math.fsum(s[a][b] for s in scatters) / nu for b in range(p))
        for a in range(p)
    )
    return pooled, _checked_factor(pooled, label)


@_equation("EQ-MEAS-CAL-110")
@_equation("EQ-MEAS-CAL-111")
@_scientific_method(
    "uncertis.separate_covariance_fit",
    operation="measurement.calibration.separate_weights_gls_fit",
)
def separate_covariance_fit(
    x: Sequence[object],
    readings: Sequence[Sequence[object]],
    *,
    covariances: Sequence[Sequence[Sequence[float]]] | None = None,
    pool: bool = False,
) -> SeparateCovarianceFit:
    """Fit ``y = G x + b`` with a covariance estimated for each standard.

    With ``z_j = (x_j', 1)'`` and the design ``Z_j = I_p kron z_j'`` of the
    stacked coefficients, the standard means satisfy
    ``ybar_j = Z_j theta + e_j``. The estimate is
    ``theta = (sum Z_j' W_j Z_j)^-1 sum Z_j' W_j ybar_j`` with
    ``W_j = r_j S_j^-1`` (``S_j`` the sample covariance of the replicates of
    standard ``j``, divisor ``r_j - 1``), which is a feasible generalized
    least squares because the weights are estimated. The returned covariance
    ``(sum Z_j' W_j Z_j)^-1`` treats the weights as known and so understates
    the variance of the estimate when the ``r_j`` are small
    [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111].

    Args:
        x: ``n`` exact reference vectors of ``q`` values (scalars for
            ``q = 1``).
        readings: For each standard its ``r_j`` replicate readings, each a
            vector of ``p`` values (a scalar for ``p = 1``). At least 2 per
            standard, and at least ``p + 1`` when ``S_j`` is estimated.
        covariances: Optional stated covariance of one reading of each
            standard (``n`` matrices ``p`` by ``p``). The weights are then
            ``r_j Sigma_j^-1`` and are known; one replicate per standard is
            allowed.
        pool: Replace every ``S_j`` by the pooled covariance
            ``sum (r_j - 1) S_j / sum (r_j - 1)`` (weights ``r_j S^-1``).
            Only the pooled matrix must then be positive definite. Not
            allowed together with ``covariances``. Whether pooling is
            justified is for :func:`equal_covariance_test` or the user. The
            result equals ``replicate_gain_fit(..., estimator="pooled")`` of
            :mod:`uncertis.measurement.calibration.calibration_gain_readings`, whose
            ``replicate_gain_inverse_prediction`` gives a better inverse
            prediction for it (``N - n`` degrees of freedom).

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, too few, a covariance is
            singular by the rule of the module, the reference vectors do not
            span the design or a sum overflows.

    References:
        [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111].

    """
    if covariances is not None and pool:
        raise ValueError("pool cannot be combined with stated covariances")
    xs, groups = _read_standards(x, readings)
    n, q, p = len(xs), len(xs[0]), len(groups[0][0])
    if n < q + 1:
        raise ValueError(f"at least {q + 1} reference standards are required")
    reps = tuple(len(g) for g in groups)
    try:
        return _fit_core(xs, groups, reps, n, q, p, covariances, pool)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("the readings are too large or too small to fit") from exc


@_equation("EQ-MEAS-CAL-110")
@_equation("EQ-MEAS-CAL-111")
def _fit_core(
    xs: Matrix,
    groups: tuple[Matrix, ...],
    reps: tuple[int, ...],
    n: int,
    q: int,
    p: int,
    covariances: Sequence[Sequence[Sequence[float]]] | None,
    pool: bool,
) -> SeparateCovarianceFit:
    """Assemble and solve the weighted normal equations.

    Args:
        xs: Reference matrix.
        groups: Replicates of each standard.
        reps: Number of replicates of each standard.
        n: Number of standards.
        q: Number of quantities.
        p: Number of channels.
        covariances: Stated covariances or ``None``.
        pool: Whether to pool.

    Returns:
        The fit.

    Raises:
        ValueError: If a covariance is singular, the design is singular or
            the result is not finite.

    References:
        [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111].

    """
    stats = [_mean_and_scatter(g) for g in groups]
    means = tuple(m for m, _ in stats)
    if covariances is not None:
        if len(covariances) != n:
            raise ValueError("covariances must have one matrix per standard")
        samples = tuple(_symmetric(c, p, "covariances") for c in covariances)
        for j, s in enumerate(samples):
            _checked_factor(s, f"covariance of standard {j}")
        weighting = "known"
    else:
        if min(reps) < 2:
            raise ValueError("every standard needs at least 2 replicates")
        scatters = tuple(s for _, s in stats)
        if pool:
            if sum(r - 1 for r in reps) < p:
                raise ValueError(
                    "the pooled covariance is singular: fewer degrees of "
                    "freedom than channels"
                )
            common, _ = _pooled(groups, scatters, "the pooled covariance")
            samples = (common,) * n
            weighting = "pooled"
        else:
            for j, r in enumerate(reps):
                if r - 1 < p:
                    raise ValueError(
                        f"standard {j} has {r} replicates for {p} channels: its "
                        "sample covariance is singular (at least p + 1 "
                        "replicates are needed)"
                    )
            samples = tuple(
                tuple(tuple(v / (r - 1) for v in row) for row in s)
                for s, r in zip(scatters, reps, strict=True)
            )
            for j, s in enumerate(samples):
                _checked_factor(s, f"sample covariance of standard {j}")
            weighting = "separate"
    if not _all_finite(*samples, means):
        raise ValueError("the readings are too large or too small to fit")
    width = q + 1
    size = p * width
    info = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for x_j, ybar, s, r in zip(xs, means, samples, reps, strict=True):
        w = tuple(tuple(r * v for v in row) for row in inverse_spd(s))
        z = tuple(x_j) + (1.0,)
        wy = matvec(w, ybar)
        for a in range(p):
            for k in range(width):
                rhs[a * width + k] += z[k] * wy[a]
                for b in range(p):
                    wab = w[a][b]
                    for t in range(width):
                        info[a * width + k][b * width + t] += wab * z[k] * z[t]
    sym = tuple(
        tuple(0.5 * (info[i][k] + info[k][i]) for k in range(size)) for i in range(size)
    )
    try:
        cov = inverse_spd(sym)
    except ValueError as exc:
        raise ValueError("the reference vectors do not span the design") from exc
    theta = matvec(cov, tuple(rhs))
    if not (_all_finite(cov) and all(math.isfinite(t) for t in theta)):
        raise ValueError("the readings are too large or too small to fit")
    return SeparateCovarianceFit(
        gain=tuple(tuple(theta[a * width : a * width + q]) for a in range(p)),
        offset=tuple(theta[a * width + q] for a in range(p)),
        covariance=cov,
        information=sym,
        weighting=weighting,
        weights_estimated=covariances is None,
        mean_covariances=tuple(
            tuple(tuple(v / r for v in row) for row in s)
            for s, r in zip(samples, reps, strict=True)
        ),
        sample_covariances=samples,
        replicates=reps,
        means=means,
        n=n,
    )


@dataclass(frozen=True)
class EqualCovarianceTest:
    """Likelihood-ratio-form statistic for equal covariances, Monte Carlo null law.

    Attributes:
        statistic: ``M = nu ln det S_p - sum nu_j ln det S_j``.
        p_value: ``(1 + #{M_b >= M}) / (B + 1)`` over ``B`` null draws.
        replications: The number ``B`` of null draws.
        mcse: Monte Carlo standard error ``sqrt(p (1 - p) / B)`` of the
            p-value (``p`` the p-value itself).
        n: Number of standards.
        degrees_of_freedom_total: ``nu = sum (r_j - 1)``.

    References:
        [EQ-MEAS-CAL-113].

    """

    statistic: float
    p_value: float
    replications: int
    mcse: float
    n: int
    degrees_of_freedom_total: int

    @_equation("EQ-MEAS-CAL-113")
    def rejects(self, level: float = 0.05) -> bool:
        """Return whether equal covariances are rejected at a level.

        Args:
            level: Significance level in ``(0, 1)``.

        Returns:
            ``True`` when ``p_value <= level``.

        Raises:
            ValueError: If the level is not in ``(0, 1)``.

        References:
            [EQ-MEAS-CAL-113]. No other equation is evaluated.

        """
        lv = require_finite_real(level, name="level")
        if not 0.0 < lv < 1.0:
            raise ValueError("level must be in (0, 1)")
        return self.p_value <= lv


@_equation("EQ-MEAS-CAL-113")
def _lr_statistic(scatters: Sequence[Matrix], nus: Sequence[int], p: int) -> float:
    """Return ``nu ln det S_p - sum nu_j ln det S_j`` from the scatters.

    Args:
        scatters: Sum of squares and products of each standard.
        nus: Degrees of freedom ``r_j - 1`` of each standard.
        p: Number of channels.

    Returns:
        The statistic, clipped at zero (it is non-negative in exact
        arithmetic).

    Raises:
        ValueError: If a matrix is not positive definite.

    References:
        [EQ-MEAS-CAL-113].

    """

    def logdet(matrix: Matrix) -> float:
        """Return ``ln det`` of a positive-definite matrix.

        Args:
            matrix: Covariance matrix.

        Returns:
            Twice the sum of the logarithms of the Cholesky diagonal.

        References:
            [EQ-MEAS-CAL-113]. No other equation is evaluated.

        """
        lower = cholesky(matrix)
        return 2.0 * math.fsum(math.log(lower[i][i]) for i in range(p))

    nu = sum(nus)
    pooled = tuple(
        tuple(math.fsum(s[a][b] for s in scatters) / nu for b in range(p))
        for a in range(p)
    )
    parts = [
        nu_j * logdet(tuple(tuple(v / nu_j for v in row) for row in s))
        for s, nu_j in zip(scatters, nus, strict=True)
    ]
    return max(nu * logdet(pooled) - math.fsum(parts), 0.0)


@_equation("EQ-MEAS-CAL-113")
@_scientific_method(
    "uncertis.equal_covariance_test", operation="stats.inference.covariance_homogeneity"
)
def equal_covariance_test(
    readings: Sequence[Sequence[object]],
    *,
    replications: int = 999,
    seed: int | RandomStream | None = None,
) -> EqualCovarianceTest:
    """Test that the covariance of one reading is equal for every standard.

    With ``nu_j = r_j - 1``, ``nu = sum nu_j`` and the pooled
    ``S_p = sum nu_j S_j / nu`` the statistic is
    ``M = nu ln det S_p - sum nu_j ln det S_j``, the likelihood-ratio form
    written with the unbiased covariances (divisors ``r_j - 1``); it is not
    the exact likelihood ratio, which uses the divisors ``r_j`` and ``N``
    (for equal ``r_j`` it is ``(r - 1) / r`` times minus twice the log of that
    ratio). The form is classical and was not read [EQ-MEAS-CAL-113]. ``M`` is
    unchanged when every reading is
    replaced by ``A y + c`` with ``A`` non-singular (each ``ln det`` moves by
    ``2 ln |det A|`` and the weights ``nu_j`` sum to ``nu``), so under equal
    covariances its law does not depend on the common covariance. The null law
    is therefore simulated (derived here) with covariance ``I``, the same
    ``r_j`` and the same ``p``: ``B = replications`` null data sets give
    ``p = (1 + #{M_b >= M}) / (B + 1)``. The p-value has Monte Carlo error
    ``sqrt(p (1 - p) / B)``, reported as ``mcse``; with the default
    ``B = 999`` a p-value near 0.05 is known to about 0.007. The readings are
    assumed normal; the test is sensitive to non-normality, and a failure to
    reject is not a proof of equality.

    Args:
        readings: For each standard its replicate readings, as for
            :func:`separate_covariance_fit`. Every ``S_j`` must be positive
            definite, so every standard needs at least ``p + 1`` readings,
            and at least two standards are needed.
        replications: Number ``B`` of null draws, at least 19 (default 999).
        seed: Seed of the null simulation.

    Returns:
        The test.

    Raises:
        ValueError: If the data are invalid or an ``S_j`` is singular.
        TypeError: If ``replications`` is not an integer.

    References:
        [EQ-MEAS-CAL-113].

    """
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 19:
        raise ValueError("replications must be at least 19")
    groups = tuple(_rows(item, "readings") for item in readings)
    if len(groups) < 2:
        raise ValueError("at least two standards are required")
    p = len(groups[0][0])
    if any(len(g[0]) != p for g in groups):
        raise ValueError("every reading must have the same number of channels")
    nus: list[int] = []
    scatters: list[Matrix] = []
    for j, g in enumerate(groups):
        if len(g) - 1 < p:
            raise ValueError(
                f"standard {j} has {len(g)} replicates for {p} channels: its "
                "sample covariance is singular (at least p + 1 replicates "
                "are needed)"
            )
        nus.append(len(g) - 1)
        scatters.append(_mean_and_scatter(g)[1])
    nu = sum(nus)
    try:
        for j, (s, nu_j) in enumerate(zip(scatters, nus, strict=True)):
            sj = tuple(tuple(v / nu_j for v in row) for row in s)
            _checked_factor(sj, f"sample covariance of standard {j}")
        pool_cov = tuple(
            tuple(math.fsum(s[a][b] for s in scatters) / nu for b in range(p))
            for a in range(p)
        )
        _checked_factor(pool_cov, "the pooled covariance")
        stat = _lr_statistic(scatters, nus, p)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("the readings are too large or too small to test") from exc
    rng = resolve_stream(seed).child("equal-covariance-null").generator()
    exceed = 0
    for _ in range(replications):
        null_scatters = []
        for nu_j in nus:
            rows = tuple(
                tuple(rng.gauss(0.0, 1.0) for _ in range(p)) for _ in range(nu_j + 1)
            )
            null_scatters.append(_mean_and_scatter(rows)[1])
        if _lr_statistic(null_scatters, nus, p) >= stat:
            exceed += 1
    p_value = (1.0 + exceed) / (replications + 1.0)
    return EqualCovarianceTest(
        statistic=stat,
        p_value=p_value,
        replications=replications,
        mcse=math.sqrt(p_value * (1.0 - p_value) / replications),
        n=len(groups),
        degrees_of_freedom_total=nu,
    )


@_equation("EQ-MEAS-CAL-061")
@_equation("EQ-MEAS-CAL-112")
@_equation("EQ-MEAS-CAL-114")
@_scientific_method(
    "uncertis.separate_gain_inverse_prediction",
    operation="measurement.calibration.separate_covariance_inverse_prediction",
)
def separate_gain_inverse_prediction(
    fit: SeparateCovarianceFit,
    y_new: Sequence[float] | None = None,
    new_covariance: Sequence[Sequence[float]] | None = None,
    *,
    new_readings: Sequence[object] | None = None,
    weights: Sequence[Sequence[float]] | None = None,
) -> MatrixGainInverse:
    """Invert the calibration for a new reading or the mean of several.

    Give either ``y_new`` (one reading vector, or the mean of several, with
    ``new_covariance`` the covariance of that vector) or ``new_readings``
    (``m`` replicate readings of the unknown). For ``new_readings`` the
    reading is their mean and its covariance is ``Sigma_0 / m``, with
    ``Sigma_0`` the stated ``new_covariance`` of one reading or, when it is
    omitted, the sample covariance of the ``m`` readings (needs
    ``m >= p + 1`` and a positive-definite result). The estimate and its
    covariance are those of
    :func:`~uncertis.measurement.calibration.calibration_matrix_gain.matrix_gain_inverse_prediction`
    with the covariance of the coefficients of the fit [EQ-MEAS-CAL-112]. The
    covariance of the estimated new covariance is not propagated, and the
    returned region uses the chi-square reference (``dof`` is 0 here: no
    finite-sample rule is derived); with estimated weights both understate
    the spread [EQ-MEAS-CAL-114].

    Args:
        fit: The calibration fit.
        y_new: The new reading (or mean of readings), ``p`` values.
        new_covariance: ``p`` by ``p`` covariance of ``y_new``, or of one
            reading when ``new_readings`` is given.
        new_readings: ``m`` replicate readings of the unknown ``x``.
        weights: Optional symmetric positive-definite weight matrix.

    Returns:
        The estimate, its covariance and the Jacobians.

    Raises:
        ValueError: If the inputs are inconsistent, a covariance is singular
            or the inversion is rank deficient.

    References:
        [EQ-MEAS-CAL-112], [EQ-MEAS-CAL-061].

    """
    p = fit.n_channels
    if (y_new is None) == (new_readings is None):
        raise ValueError("give exactly one of y_new and new_readings")
    if new_readings is None:
        if y_new is None or new_covariance is None:
            raise ValueError("new_covariance is required with y_new")
        y0 = _vector(y_new, "y_new")
        sigma0 = _symmetric(new_covariance, p, "new_covariance")
    else:
        rows = _rows(new_readings, "new_readings")
        if len(rows[0]) != p:
            raise ValueError("new_readings must have one value per channel")
        m = len(rows)
        mean, scatter = _mean_and_scatter(rows)
        if new_covariance is not None:
            per_reading = _symmetric(new_covariance, p, "new_covariance")
        else:
            if m - 1 < p:
                raise ValueError(
                    f"{m} new readings for {p} channels: their sample "
                    "covariance is singular (at least p + 1 readings are "
                    "needed), state new_covariance instead"
                )
            per_reading = tuple(tuple(v / (m - 1) for v in row) for row in scatter)
            _checked_factor(per_reading, "the sample covariance of the new readings")
        y0 = mean
        sigma0 = tuple(tuple(v / m for v in row) for row in per_reading)
    pooled = tuple(
        tuple(
            math.fsum(
                r * s[a][b]
                for r, s in zip(fit.replicates, fit.sample_covariances, strict=True)
            )
            / sum(fit.replicates)
            for b in range(p)
        )
        for a in range(p)
    )
    q = fit.n_inputs
    shim = MatrixGainFit(
        gain=fit.gain,
        offset=fit.offset,
        covariance=fit.covariance,
        error_covariance=pooled,
        error_known=not fit.weights_estimated,
        design_inverse=tuple(
            tuple(1.0 if a == b else 0.0 for b in range(q + 1)) for a in range(q + 1)
        ),
        n=fit.n,
        dof=0,
    )
    return matrix_gain_inverse_prediction(shim, y0, sigma0, weights=weights)


@dataclass(frozen=True)
class SeparateCovarianceCoverageStudy:
    """Seeded coverage of the stated covariances of a separate-covariance fit.

    Attributes:
        coefficient_coverage: Share of replications whose Wald region
            ``(theta_hat - theta)' C^-1 (theta_hat - theta) <= c`` contains the
            true stacked coefficients, ``c`` the chi-square quantile with
            ``p (q + 1)`` degrees of freedom.
        coefficient_mcse: ``sqrt(c (1 - c) / R)`` for that share.
        inverse_coverage: Share of replications whose region of the inverse
            prediction (chi-square with ``q`` degrees of freedom) contains the
            true ``x``.
        inverse_mcse: Monte Carlo standard error of that share.
        variance_ratio: For each stacked coefficient the sample variance of
            the estimate divided by the mean stated variance (1 when the stated
            covariance is right).
        level: Nominal level.
        replications: Number of replications.
        weights: ``"known"``, ``"estimated"`` or ``"pooled"``.
        replicates: ``r_j`` of each standard.

    References:
        [EQ-MEAS-CAL-114].

    """

    coefficient_coverage: float
    coefficient_mcse: float
    inverse_coverage: float
    inverse_mcse: float
    variance_ratio: Vector
    level: float
    replications: int
    weights: str
    replicates: tuple[int, ...]


@_equation("EQ-MEAS-CAL-114")
@_scientific_method(
    "uncertis.separate_covariance_coverage_study",
    operation="measurement.calibration.coverage_study_for_stated_covariances",
)
def separate_covariance_coverage_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    true_x: Sequence[float],
    covariances: Sequence[Sequence[Sequence[float]]],
    replicates: int | Sequence[int],
    new_covariance: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    replications: int = 1000,
    weights: str = "estimated",
    seed: int | RandomStream | None = None,
) -> SeparateCovarianceCoverageStudy:
    """Simulate the coverage of the stated covariances of the fit.

    Each replication draws ``r_j`` normal readings for every standard from
    the true covariance ``covariances[j]``, fits the calibration with the
    true covariances (``weights="known"``, where the stated covariance is
    exact), the sample covariances (``"estimated"``) or their pool
    (``"pooled"``), draws a new reading at ``true_x`` and records whether the
    Wald region of the coefficients and the region of the inverse prediction
    contain the truth [EQ-MEAS-CAL-114].

    Args:
        gain: True ``p`` by ``q`` gain matrix.
        offset: True offsets.
        design: ``n`` reference vectors.
        true_x: The unknown ``x`` of the new reading.
        covariances: True covariance of one reading of each standard.
        replicates: ``r_j``, one integer for all or one per standard.
        new_covariance: Covariance of the new reading.
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        weights: ``"known"``, ``"estimated"`` or ``"pooled"``.
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.
        TypeError: If ``replications`` is not an integer.

    References:
        [EQ-MEAS-CAL-114].

    """
    g = _rows(gain, "gain")
    p, q = len(g), len(g[0])
    b = _vector(offset, "offset")
    xs = _rows(design, "design")
    x0 = _vector(true_x, "true_x")
    if len(b) != p or len(x0) != q or len(xs[0]) != q:
        raise ValueError("gain, offset, design and true_x disagree in shape")
    n = len(xs)
    covs = tuple(_symmetric(c, p, "covariances") for c in covariances)
    if len(covs) != n:
        raise ValueError("covariances must have one matrix per standard")
    sig0 = _symmetric(new_covariance, p, "new_covariance")
    if isinstance(replicates, bool):
        raise ValueError("replicates must be positive integers, one per standard")
    if isinstance(replicates, int):
        reps = (replicates,) * n
    else:
        reps = tuple(replicates)
    if len(reps) != n or any(
        isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in reps
    ):
        raise ValueError("replicates must be positive integers, one per standard")
    if weights not in ("known", "estimated", "pooled"):
        raise ValueError("weights must be 'known', 'estimated' or 'pooled'")
    if weights != "known" and min(reps) < 2:
        raise ValueError("estimated weights need at least 2 replicates")
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    rng = resolve_stream(seed).child("separate-covariance-coverage").generator()
    factors = tuple(cholesky_semidefinite(c) for c in covs)
    factor0 = cholesky_semidefinite(sig0)
    means = tuple(
        tuple(a + c for a, c in zip(matvec(g, row), b, strict=True)) for row in xs
    )
    mean_new = tuple(a + c for a, c in zip(matvec(g, x0), b, strict=True))
    truth = _flatten(g, b)
    size = len(truth)
    radius_theta = float(ChiSquare(size).quantile(lv))
    hits_theta = hits_x = 0
    sums = [0.0] * size
    squares = [0.0] * size
    predicted = [0.0] * size
    for _ in range(replications):
        data = tuple(
            tuple(
                tuple(m + e for m, e in zip(mu, _gauss_vector(rng, f), strict=True))
                for _ in range(r)
            )
            for mu, f, r in zip(means, factors, reps, strict=True)
        )
        fit = separate_covariance_fit(
            xs,
            data,
            covariances=covs if weights == "known" else None,
            pool=weights == "pooled",
        )
        theta = _flatten(fit.gain, fit.offset)
        d = tuple(t - s for t, s in zip(theta, truth, strict=True))
        pd = matvec(fit.information, d)
        if math.fsum(a * c for a, c in zip(d, pd, strict=True)) <= radius_theta:
            hits_theta += 1
        for i in range(size):
            sums[i] += d[i]
            squares[i] += d[i] * d[i]
            predicted[i] += fit.covariance[i][i]
        y0 = tuple(
            m + e for m, e in zip(mean_new, _gauss_vector(rng, factor0), strict=True)
        )
        inv = separate_gain_inverse_prediction(fit, y0, sig0)
        if inv.contains(x0, lv):
            hits_x += 1
    r = replications
    ratio = tuple(
        ((squares[i] - sums[i] * sums[i] / r) / (r - 1)) / (predicted[i] / r)
        for i in range(size)
    )
    c_theta, c_x = hits_theta / r, hits_x / r
    return SeparateCovarianceCoverageStudy(
        coefficient_coverage=c_theta,
        coefficient_mcse=math.sqrt(c_theta * (1.0 - c_theta) / r),
        inverse_coverage=c_x,
        inverse_mcse=math.sqrt(c_x * (1.0 - c_x) / r),
        variance_ratio=ratio,
        level=lv,
        replications=r,
        weights=weights,
        replicates=reps,
    )
