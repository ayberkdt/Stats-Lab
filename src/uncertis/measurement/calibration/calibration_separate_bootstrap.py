"""Parametric bootstrap covariance of the feasible GLS gain and offset.

:func:`~uncertis.measurement.calibration.calibration_separate_covariance.separate_covariance_fit`
weights each standard by ``r_j S_j^-1`` with ``S_j`` estimated from its own
replicates. The covariance it returns treats these weights as known and
understates the variance of the estimate when the ``r_j`` are small. This
module measures that variance directly instead of correcting it.

- :func:`separate_covariance_bootstrap` fits the data once, then ``B`` times:
  every standard ``j`` gets ``r_j`` new readings drawn from
  ``N(G_hat x_j + b_hat, S_j)``, each ``S_j`` is re-estimated from the
  redrawn readings, the fit is repeated, and the covariance of the ``B``
  coefficient vectors is reported [EQ-MEAS-CAL-115]. It estimates the variance
  of the feasible generalized least squares *including* the estimation of the
  weights, in the bootstrap world whose truth is the fitted model with the
  estimated covariances. It is itself random: ``B`` draws give each variance a
  Monte Carlo relative standard error ``sqrt((k - 1) / B)`` with ``k`` the
  sample kurtosis of that coefficient (about ``sqrt(2 / B)`` when the
  coefficient is near normal), reported per coefficient; it shrinks like
  ``B^-1/2``. This is an asymptotic plug-in approximation: with few
  replicates the coefficients are heavy-tailed, the sample kurtosis is then
  too low at small ``B``, and the reported error understates the seed-to-seed
  spread of the variance (a review run measured the spread at 1.13 times the
  reported error at ``B`` = 100 and 1.31 times at ``B`` = 400, which is
  likely but not settled). It does not remove the sampling error of ``S_j`` themselves:
  with few replicates the fitted ``S_j`` can be far from ``Sigma_j``, and the
  bootstrap then inherits that error, so it need not reach the true variance.
- :func:`separate_bootstrap_coverage_study` repeats the whole procedure on
  simulated data of a known truth and compares the Wald region built with the
  bootstrap covariance against the one built with the known-weights
  covariance returned by the fit [EQ-MEAS-CAL-116].

What is derived and what is not. The bootstrap scheme, the Monte Carlo error
of a bootstrap variance and the study are derived here. That the sample
covariance of normal replicates is positive definite with probability one
when ``r_j - 1 >= p`` is classical and not read. No source was read for this
module, and no
published small-sample correction of the covariance is implemented under its
name: an analytic correction remains not started. Only the separate weighting
of the fit is bootstrapped (not the pooled or the stated one: with stated
covariances the weights are known and the returned covariance is already
exact).

Refusals. As for the fit: fewer than ``p + 1`` replicates for a standard,
NaN, infinite and ragged readings, a singular ``S_j``. ``B`` below 50 and a
non-integer ``B`` are refused (50 is a floor chosen here, not a theorem; at
50 the relative error of a variance can still be 0.4 or more for heavy-tailed
coefficients). A bootstrap covariance that is not positive
definite is refused in the Wald region of the study.

Tests check: reproducibility with a seed, the bootstrap draws against a dense
simulation written in the test (explicit closed forms for a line, another
generator), the approach to the known-weights covariance for very large
``r_j`` (a regression guard with a window about 0.37 wide, which a scale
error of 0.8 or 1.25 in the ``S_j`` passes), the refusals, and a
coverage study labelled as a regression guard of the simulation.

References:
    [EQ-MEAS-CAL-115], [EQ-MEAS-CAL-116], [EQ-MEAS-CAL-110],
    [EQ-MEAS-CAL-111], [EQ-MEAS-CAL-114].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.measurement.calibration.calibration_gain_eiv import _flatten
from uncertis.measurement.calibration.calibration_matrix_gain import (
    _covariance as _symmetric,
)
from uncertis.measurement.calibration.calibration_matrix_gain import (
    _rows,
    _vector,
)
from uncertis.measurement.calibration.calibration_separate_covariance import (
    SeparateCovarianceFit,
    _gauss_vector,
    separate_covariance_fit,
)
from uncertis.numerics.linalg import cholesky_semidefinite, inverse_spd, matvec
from uncertis.stats.distributions import ChiSquare

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

MIN_BOOTSTRAP = 50


@dataclass(frozen=True)
class SeparateCovarianceBootstrap:
    """Bootstrap covariance of the stacked gain and offset.

    Attributes:
        gain: Gain of the fit to the data.
        offset: Offset of the fit to the data.
        covariance: Sample covariance (divisor ``B - 1``) of the ``B``
            bootstrap coefficient vectors, ordered as in
            :class:`SeparateCovarianceFit`.
        known_covariance: The covariance of the fit, with the weights taken as
            known.
        variance_ratio: Bootstrap variance over the known-weights variance for
            each coefficient (above 1 when the stated covariance understates).
        variance_mcse: Monte Carlo standard error of each bootstrap variance,
            ``var * sqrt((k - 1) / B)`` with ``k`` the sample kurtosis. An
            approximation that understates the error at small ``B`` for
            heavy-tailed coefficients.
        bias: Mean of the bootstrap coefficients minus the fitted ones.
        n_boot: ``B``.
        replicates: ``r_j`` of each standard.

    References:
        [EQ-MEAS-CAL-115].

    """

    gain: Matrix
    offset: Vector
    covariance: Matrix
    known_covariance: Matrix
    variance_ratio: Vector
    variance_mcse: Vector
    bias: Vector
    n_boot: int
    replicates: tuple[int, ...]


@_equation("EQ-MEAS-CAL-115")
def _check_n_boot(n_boot: object) -> int:
    """Return ``B`` after checking it is an integer of at least 50.

    Args:
        n_boot: Candidate bootstrap size.

    Returns:
        The size.

    Raises:
        TypeError: If it is not an integer.
        ValueError: If it is below the minimum.

    References:
        [EQ-MEAS-CAL-115]. No mathematical equation is evaluated.

    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, int):
        raise TypeError("n_boot must be an integer")
    if n_boot < MIN_BOOTSTRAP:
        raise ValueError(f"n_boot must be at least {MIN_BOOTSTRAP}")
    return n_boot


@_equation("EQ-MEAS-CAL-115")
def _bootstrap_thetas(
    fit: SeparateCovarianceFit,
    xs: Matrix,
    n_boot: int,
    rng: random.Random,
) -> list[Vector]:
    """Draw ``B`` refits of the separate fit from the fitted model.

    Args:
        fit: The fit to the data (its means and ``S_j`` define the model).
        xs: Reference vectors.
        n_boot: Number of bootstrap fits.
        rng: Source of normal draws.

    Returns:
        The stacked coefficient vectors of the refits.

    References:
        [EQ-MEAS-CAL-115].

    """
    factors = tuple(cholesky_semidefinite(s) for s in fit.sample_covariances)
    centres = tuple(
        tuple(a + c for a, c in zip(matvec(fit.gain, row), fit.offset, strict=True))
        for row in xs
    )
    out: list[Vector] = []
    for _ in range(n_boot):
        data = tuple(
            tuple(
                tuple(m + e for m, e in zip(mu, _gauss_vector(rng, f), strict=True))
                for _ in range(r)
            )
            for mu, f, r in zip(centres, factors, fit.replicates, strict=True)
        )
        try:
            refit = separate_covariance_fit(xs, data)
        except ValueError as exc:
            raise ValueError(
                "a bootstrap replicate was singular (its redrawn sample "
                f"covariance was refused: {exc}); the data themselves were "
                "accepted, try more replicates per standard"
            ) from exc
        out.append(_flatten(refit.gain, refit.offset))
    return out


@_equation("EQ-MEAS-CAL-115")
def _moments(thetas: Sequence[Vector]) -> tuple[Vector, Matrix, Vector]:
    """Return the mean, covariance and relative variance error of draws.

    Args:
        thetas: ``B`` vectors of equal length.

    Returns:
        The mean, the covariance with divisor ``B - 1`` and for each
        coordinate the relative Monte Carlo standard error of its variance,
        ``sqrt((k - 1) / B)`` with ``k = m4 / m2^2``.

    References:
        [EQ-MEAS-CAL-115].

    """
    b, size = len(thetas), len(thetas[0])
    mean = tuple(math.fsum(t[i] for t in thetas) / b for i in range(size))
    cov = tuple(
        tuple(
            math.fsum((t[i] - mean[i]) * (t[k] - mean[k]) for t in thetas) / (b - 1)
            for k in range(size)
        )
        for i in range(size)
    )
    rel = []
    for i in range(size):
        m2 = math.fsum((t[i] - mean[i]) ** 2 for t in thetas) / b
        m4 = math.fsum((t[i] - mean[i]) ** 4 for t in thetas) / b
        kurt = m4 / (m2 * m2) if m2 > 0.0 else float("nan")
        rel.append(math.sqrt(max(kurt - 1.0, 0.0) / b))
    return mean, cov, tuple(rel)


@_equation("EQ-MEAS-CAL-111")
@_equation("EQ-MEAS-CAL-115")
@_scientific_method(
    "uncertis.separate_covariance_bootstrap",
    operation="measurement.calibration.feasible_fit_uncertainty",
)
def separate_covariance_bootstrap(
    x: Sequence[object],
    readings: Sequence[Sequence[object]],
    *,
    n_boot: int = 500,
    seed: int | RandomStream | None = None,
) -> SeparateCovarianceBootstrap:
    """Bootstrap the covariance of the feasible GLS gain and offset.

    Fits ``readings`` with separate weights, then ``n_boot`` times redraws
    ``r_j`` readings per standard from ``N(G_hat x_j + b_hat, S_j)``,
    re-estimates every ``S_j`` and refits; the covariance of the refitted
    coefficients estimates the variance of the feasible fit including the
    estimation of the weights [EQ-MEAS-CAL-115]. The result is random: see
    ``variance_mcse``, which shrinks like ``n_boot ** -0.5``.

    Args:
        x: ``n`` exact reference vectors (scalars for ``q = 1``).
        readings: For each standard its ``r_j`` replicate readings (at least
            ``p + 1`` each).
        n_boot: Bootstrap size, an integer of at least 50.
        seed: Seed of the draws (an integer, a ``RandomStream`` or ``None``).

    Returns:
        The bootstrap covariance with its Monte Carlo errors.

    Raises:
        TypeError: If ``n_boot`` is not an integer.
        ValueError: If the data are invalid (see
            :func:`~uncertis.measurement.calibration.calibration_separate_covariance.separate_covariance_fit`)
            or ``n_boot`` is below 50.

    References:
        [EQ-MEAS-CAL-115], [EQ-MEAS-CAL-111].

    """
    boot = _check_n_boot(n_boot)
    xs = _rows(x, "x")
    fit = separate_covariance_fit(xs, readings)
    rng = resolve_stream(seed).child("separate-covariance-bootstrap").generator()
    thetas = _bootstrap_thetas(fit, xs, boot, rng)
    mean, cov, rel = _moments(thetas)
    theta = _flatten(fit.gain, fit.offset)
    size = len(theta)
    return SeparateCovarianceBootstrap(
        gain=fit.gain,
        offset=fit.offset,
        covariance=cov,
        known_covariance=fit.covariance,
        variance_ratio=tuple(cov[i][i] / fit.covariance[i][i] for i in range(size)),
        variance_mcse=tuple(cov[i][i] * rel[i] for i in range(size)),
        bias=tuple(m - t for m, t in zip(mean, theta, strict=True)),
        n_boot=boot,
        replicates=fit.replicates,
    )


@dataclass(frozen=True)
class SeparateBootstrapCoverageStudy:
    """Coverage of the Wald region with the bootstrap and the known-weights covariance.

    Attributes:
        bootstrap_coverage: Share of replications whose region built with the
            bootstrap covariance contains the true coefficients.
        known_coverage: The same with the covariance that treats the weights
            as known.
        bootstrap_mcse: ``sqrt(c (1 - c) / R)`` for the first share.
        known_mcse: The same for the second share.
        variance_ratio: Mean over replications of the bootstrap variance over
            the known-weights variance, for each coefficient.
        level: Nominal level.
        replications: ``R``.
        n_boot: ``B`` of each replication.
        replicates: ``r_j`` of each standard.

    References:
        [EQ-MEAS-CAL-116].

    """

    bootstrap_coverage: float
    known_coverage: float
    bootstrap_mcse: float
    known_mcse: float
    variance_ratio: Vector
    level: float
    replications: int
    n_boot: int
    replicates: tuple[int, ...]


@_equation("EQ-MEAS-CAL-116")
def _wald(theta: Vector, truth: Vector, cov: Matrix, radius: float) -> bool:
    """Return whether the Wald region of ``cov`` contains the truth.

    Args:
        theta: Estimate.
        truth: True coefficients.
        cov: Covariance used in the region.
        radius: Chi-square quantile bounding the quadratic form.

    Returns:
        ``True`` when ``(theta - truth)' cov^-1 (theta - truth) <= radius``.

    Raises:
        ValueError: If ``cov`` is not positive definite.

    References:
        [EQ-MEAS-CAL-116].

    """
    d = tuple(t - s for t, s in zip(theta, truth, strict=True))
    pd = matvec(inverse_spd(cov), d)
    return math.fsum(a * c for a, c in zip(d, pd, strict=True)) <= radius


@_equation("EQ-MEAS-CAL-116")
@_scientific_method(
    "uncertis.separate_bootstrap_coverage_study",
    operation="measurement.calibration.bootstrap_coverage_study",
)
def separate_bootstrap_coverage_study(
    gain: Sequence[Sequence[float]],
    offset: Sequence[float],
    design: Sequence[object],
    covariances: Sequence[Sequence[Sequence[float]]],
    replicates: int | Sequence[int],
    *,
    level: float = 0.95,
    replications: int = 200,
    n_boot: int = 100,
    seed: int | RandomStream | None = None,
) -> SeparateBootstrapCoverageStudy:
    """Simulate the coverage of the bootstrap and of the known-weights region.

    Each replication draws ``r_j`` normal readings per standard from the true
    model, fits with separate weights, bootstraps the covariance with
    ``n_boot`` redraws and records whether the Wald region of the coefficients
    built with it, and the one built with the covariance of the fit, contain
    the truth [EQ-MEAS-CAL-116]. The cost is ``replications * (n_boot + 1)``
    fits.

    Args:
        gain: True ``p`` by ``q`` gain.
        offset: True offsets.
        design: ``n`` reference vectors.
        covariances: True covariance of one reading of each standard.
        replicates: ``r_j``, one integer for all or one per standard.
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        n_boot: Bootstrap size of each replication (at least 50).
        seed: Seed of the study.

    Returns:
        The study.

    Raises:
        TypeError: If a count is not an integer.
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-116].

    """
    g = _rows(gain, "gain")
    p, q = len(g), len(g[0])
    b = _vector(offset, "offset")
    xs = _rows(design, "design")
    if len(b) != p or len(xs[0]) != q:
        raise ValueError("gain, offset and design disagree in shape")
    n = len(xs)
    covs = tuple(_symmetric(c, p, "covariances") for c in covariances)
    if len(covs) != n:
        raise ValueError("covariances must have one matrix per standard")
    if isinstance(replicates, bool):
        raise ValueError("replicates must be positive integers, one per standard")
    reps = (replicates,) * n if isinstance(replicates, int) else tuple(replicates)
    if len(reps) != n or any(
        isinstance(r, bool) or not isinstance(r, int) or r < p + 1 for r in reps
    ):
        raise ValueError("replicates must be integers of at least p + 1, one each")
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    boot = _check_n_boot(n_boot)
    rng = resolve_stream(seed).child("separate-bootstrap-coverage").generator()
    factors = tuple(cholesky_semidefinite(c) for c in covs)
    means = tuple(
        tuple(a + c for a, c in zip(matvec(g, row), b, strict=True)) for row in xs
    )
    truth = _flatten(g, b)
    size = len(truth)
    radius = float(ChiSquare(size).quantile(lv))
    hits_boot = hits_known = 0
    ratios = [0.0] * size
    for _ in range(replications):
        data = tuple(
            tuple(
                tuple(m + e for m, e in zip(mu, _gauss_vector(rng, f), strict=True))
                for _ in range(r)
            )
            for mu, f, r in zip(means, factors, reps, strict=True)
        )
        fit = separate_covariance_fit(xs, data)
        theta = _flatten(fit.gain, fit.offset)
        thetas = _bootstrap_thetas(fit, xs, boot, rng)
        _, cov, _ = _moments(thetas)
        hits_boot += _wald(theta, truth, cov, radius)
        hits_known += _wald(theta, truth, fit.covariance, radius)
        for i in range(size):
            ratios[i] += cov[i][i] / fit.covariance[i][i]
    r = replications
    cb, ck = hits_boot / r, hits_known / r
    return SeparateBootstrapCoverageStudy(
        bootstrap_coverage=cb,
        known_coverage=ck,
        bootstrap_mcse=math.sqrt(cb * (1.0 - cb) / r),
        known_mcse=math.sqrt(ck * (1.0 - ck) / r),
        variance_ratio=tuple(v / r for v in ratios),
        level=lv,
        replications=r,
        n_boot=boot,
        replicates=reps,
    )
