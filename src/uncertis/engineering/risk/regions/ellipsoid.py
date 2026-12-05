"""Conformity risks of a measurand in three or more components with ellipsoidal regions.

A true value ``q ~ N(mu, Sigma_q)`` in ``R^k`` is read as ``y = q + e`` with
``e ~ N(0, Sigma_e)`` independent of ``q``. The item conforms when ``q`` lies
in the ellipsoid ``T = {x : (x - c)' M (x - c) <= h}`` and a reading is
accepted when ``y`` lies in an ellipsoid ``A`` of the same kind. The module
extends :mod:`uncertis.engineering.risk.regions.bivariate`, which handles the plane, to
any dimension (derived here).

*Probability of an ellipsoid.* Write ``M = L L'`` and ``u = L'(x - c)``. Then
``(x - c)' M (x - c) = |u|^2`` and ``u`` is normal with mean ``L'(m - c)`` and
covariance ``L' S L``, so ``P(X in E) = P(|u| <= sqrt(h))`` is the probability
content of a ball about the origin for a general normal law. That is the
distribution function of a positive definite quadratic form in normal
variables, evaluated by the non-negative chi-square mixture of
:func:`uncertis.stats.multivariate.gaussian_ball_probability` whose truncation
error is bounded [EQ-MEAS-CONF-060]. The bound is reported with the result;
at ``k = 2`` the value equals the one-dimensional integral of
:func:`uncertis.engineering.risk.region_probability`, and for a sphere and a centred
isotropic law it is a chi-square distribution function.

*Specific risks.* For a reading ``y`` the true value has the posterior
``N(K y + b, S)`` with ``S = (Sigma_q^-1 + Sigma_e^-1)^-1`` (or ``Sigma_e``
for a flat prior); the specific consumer's risk of accepting is
``1 - P(q in T | y)`` and the specific producer's risk of rejecting is
``P(q in T | y)`` [EQ-MEAS-CONF-061].

The series needs terms in proportion to the squared Mahalanobis offset of the
region from the law and to the condition number of ``L' S L``; when
``max_terms`` runs out the result says ``converged = False`` with the
remaining bound, and the probability is then not reliable.

Global risks of an ellipsoidal acceptance region are not evaluated here: the
joint probability ``P(accept and conform)`` is a ``k``-dimensional integral,
evaluated in :mod:`uncertis.engineering.risk.regions.ellipsoid_global`.

References:
    [EQ-MEAS-CONF-060], [EQ-MEAS-CONF-061], [REF-JCGM-106-2012, Section 9.4],
    [REF-RUBEN-1962].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis.core import require_finite_real
from uncertis.numerics.linalg import (
    cholesky,
    inverse_spd,
    matmul,
    matvec,
    symmetrize,
    transpose,
)
from uncertis.stats.multivariate import gaussian_ball_probability

__all__ = [
    "Ellipsoid",
    "EllipsoidProbability",
    "EllipsoidSpecificRisk",
    "ellipsoid_probability",
    "ellipsoid_specific_risk",
]

Vec = tuple[float, ...]
Mat = tuple[tuple[float, ...], ...]


def _vector(values: Sequence[float], name: str, size: int | None = None) -> Vec:
    """Validate a vector of finite reals.

    Args:
        values: The components.
        name: Name for messages.
        size: Required length, or ``None`` for any positive length.

    Returns:
        The vector as a tuple of floats.

    Raises:
        ValueError: If it is empty, has the wrong length or has a value that
            is not finite.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation is evaluated.

    """
    out = tuple(float(require_finite_real(v, name=name)) for v in values)
    if not out or (size is not None and len(out) != size):
        raise ValueError(
            f"{name} must have {size} components"
            if size is not None
            else f"{name} must not be empty"
        )
    return out


def _spd(rows: Sequence[Sequence[float]], name: str, size: int) -> Mat:
    """Validate a symmetric positive definite matrix of a given size.

    Args:
        rows: The rows.
        name: Name for messages.
        size: Required order.

    Returns:
        The symmetrized matrix.

    Raises:
        ValueError: If it is not ``size`` by ``size``, not symmetric (relative
            1e-12) or not positive definite.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation is evaluated.

    """
    if len(rows) != size or any(len(r) != size for r in rows):
        raise ValueError(f"{name} must be a {size} by {size} matrix")
    sym = symmetrize(rows, name=name)
    cholesky(sym)
    return sym


@dataclass(frozen=True)
class Ellipsoid:
    """A solid ellipsoid ``{x : (x - c)' M (x - c) <= level}``.

    Args:
        center: Centre ``c`` in ``R^k``.
        matrix: Symmetric positive definite ``k`` by ``k`` shape matrix ``M``.
        level: Positive right-hand side ``h`` (default 1); the semi-axes are
            ``sqrt(h / mu_i)`` for the eigenvalues ``mu_i`` of ``M``.

    Raises:
        ValueError: If the sizes disagree, ``matrix`` is not symmetric
            positive definite or ``level`` is not positive.

    References:
        [EQ-MEAS-CONF-060].

    """

    center: Vec
    matrix: Mat
    level: float = 1.0

    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-CONF-060]. No mathematical equation is evaluated.

        """
        center = _vector(self.center, "center")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "matrix", _spd(self.matrix, "matrix", len(center)))
        level = float(require_finite_real(self.level, name="level"))
        if level <= 0.0:
            raise ValueError("level must be positive")
        object.__setattr__(self, "level", level)

    @classmethod
    def ball(cls, center: Sequence[float], radius: float) -> Ellipsoid:
        """Return the ball of a given radius.

        Args:
            center: Centre of the ball.
            radius: Positive radius.

        Returns:
            The ellipsoid with ``M`` the identity and ``level = radius^2``.

        Raises:
            ValueError: If the radius is not positive.

        References:
            [EQ-MEAS-CONF-060]. No mathematical equation is evaluated.

        """
        c = _vector(center, "center")
        r = float(require_finite_real(radius, name="radius"))
        if r <= 0.0:
            raise ValueError("radius must be positive")
        eye = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(len(c))) for i in range(len(c))
        )
        return cls(c, eye, r * r)

    @property
    def dimension(self) -> int:
        """Return the number of components ``k``.

        Returns:
            The dimension.

        References:
            [EQ-MEAS-CONF-060]. No mathematical equation is evaluated.

        """
        return len(self.center)

    def contains(self, point: Sequence[float]) -> bool:
        """Return whether a point is in the closed ellipsoid.

        Args:
            point: A point in ``R^k``.

        Returns:
            ``True`` if ``(p - c)' M (p - c) <= level``.

        Raises:
            ValueError: If the point has the wrong length.

        References:
            [EQ-MEAS-CONF-060].

        """
        p = _vector(point, "point", self.dimension)
        d = tuple(a - b for a, b in zip(p, self.center, strict=True))
        md = matvec(self.matrix, d)
        return math.fsum(a * b for a, b in zip(d, md, strict=True)) <= self.level


@dataclass(frozen=True)
class EllipsoidProbability:
    """Probability that a normal vector lies in an ellipsoid.

    Args:
        probability: ``P(X in E)``.
        error_bound: Upper bound of the truncation error of the series (up to
            rounding of its weight sum).
        terms: Series terms used.
        converged: Whether the stopping rule was met before the term limit.

    References:
        [EQ-MEAS-CONF-060].

    """

    probability: float
    error_bound: float
    terms: int
    converged: bool


def ellipsoid_probability(
    ellipsoid: Ellipsoid,
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-12,
    max_terms: int = 4000,
) -> EllipsoidProbability:
    """Return the probability that ``X ~ N(mean, covariance)`` is in an ellipsoid.

    With ``M = L L'`` the vector ``u = L'(X - c)`` is normal with mean
    ``L'(m - c)`` and covariance ``L' S L``, and ``X`` is in the ellipsoid
    exactly when ``|u|^2 <= level``; the ball probability of ``u`` is a
    non-negative mixture of chi-square distribution functions with a bounded
    truncation error [EQ-MEAS-CONF-060].

    Args:
        ellipsoid: The region.
        mean: Mean of ``X``.
        covariance: Symmetric positive definite covariance of ``X``.
        tolerance: Relative truncation tolerance of the series.
        max_terms: Largest number of series terms; an elongated region or law
            (large condition number of ``L' S L``) needs more terms.

    Returns:
        The probability with its truncation bound.

    Raises:
        ValueError: If a size is wrong or the covariance is not symmetric
            positive definite.

    References:
        [EQ-MEAS-CONF-060], [REF-RUBEN-1962].

    """
    k = ellipsoid.dimension
    m = _vector(mean, "mean", k)
    s = _spd(covariance, "covariance", k)
    lower = cholesky(ellipsoid.matrix)
    g = transpose(lower)
    d = tuple(a - b for a, b in zip(m, ellipsoid.center, strict=True))
    cov_u = symmetrize(matmul(matmul(g, s), lower), name="covariance")
    ball = gaussian_ball_probability(
        matvec(g, d),
        cov_u,
        math.sqrt(ellipsoid.level),
        tolerance=tolerance,
        max_terms=max_terms,
    )
    return EllipsoidProbability(
        ball.probability, ball.error_estimate, ball.terms, ball.converged
    )


@dataclass(frozen=True)
class EllipsoidSpecificRisk:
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
        error_bound: Truncation bound of the conformance probability.

    References:
        [EQ-MEAS-CONF-061].

    """

    posterior_mean: Vec
    posterior_covariance: Mat
    conform_probability: float
    consumer_risk: float
    producer_risk: float
    accepted: bool | None
    error_bound: float


def _posterior(
    prior_mean: Vec | None, prior_cov: Mat | None, error_cov: Mat
) -> tuple[Mat, Mat, Vec]:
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
        [EQ-MEAS-CONF-061].

    """
    k = len(error_cov)
    if prior_cov is None or prior_mean is None:
        eye = tuple(tuple(1.0 if i == j else 0.0 for j in range(k)) for i in range(k))
        return error_cov, eye, (0.0,) * k
    pq, pe = inverse_spd(prior_cov), inverse_spd(error_cov)
    total = tuple(tuple(pq[i][j] + pe[i][j] for j in range(k)) for i in range(k))
    s = inverse_spd(total)
    return s, matmul(s, pe), matvec(matmul(s, pq), prior_mean)


def ellipsoid_specific_risk(
    reading: Sequence[float],
    tolerance_region: Ellipsoid,
    error_covariance: Sequence[Sequence[float]],
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    acceptance: Ellipsoid | None = None,
    series_tolerance: float = 1e-12,
    max_terms: int = 4000,
) -> EllipsoidSpecificRisk:
    """Return the specific conformance probability and risks of a reading.

    The posterior of the true value is ``N(K y + b, S)``; without a prior it
    is ``N(y, Sigma_e)``. The specific consumer's risk is
    ``1 - P(q in T | y)`` and the producer's is ``P(q in T | y)``, the
    probability being the ellipsoid probability of
    :func:`ellipsoid_probability` [EQ-MEAS-CONF-061].

    Args:
        reading: The reading ``y`` in ``R^k``.
        tolerance_region: Tolerance ellipsoid ``T``.
        error_covariance: Covariance of the reading error.
        prior_mean: Prior mean of the true value, or ``None`` for a flat prior.
        prior_covariance: Prior covariance, or ``None`` for a flat prior.
        acceptance: Optional acceptance ellipsoid, only to set ``accepted``.
        series_tolerance: Relative truncation tolerance of the series.
        max_terms: Largest number of series terms.

    Returns:
        The posterior, the conformance probability and the two risks.

    Raises:
        ValueError: If an input is invalid or exactly one of the prior mean
            and covariance is given.

    References:
        [EQ-MEAS-CONF-061], [REF-JCGM-106-2012, Section 9.4].

    """
    k = tolerance_region.dimension
    y = _vector(reading, "reading", k)
    if (prior_mean is None) != (prior_covariance is None):
        raise ValueError("give both prior_mean and prior_covariance or neither")
    pm = None if prior_mean is None else _vector(prior_mean, "prior_mean", k)
    pc = (
        None
        if prior_covariance is None
        else _spd(prior_covariance, "prior_covariance", k)
    )
    se = _spd(error_covariance, "error_covariance", k)
    s, gain, shift = _posterior(pm, pc, se)
    m = tuple(a + b for a, b in zip(matvec(gain, y), shift, strict=True))
    p = ellipsoid_probability(
        tolerance_region, m, s, tolerance=series_tolerance, max_terms=max_terms
    )
    return EllipsoidSpecificRisk(
        m,
        symmetrize(s, name="posterior_covariance"),
        p.probability,
        1.0 - p.probability,
        p.probability,
        None if acceptance is None else acceptance.contains(y),
        p.error_bound,
    )
