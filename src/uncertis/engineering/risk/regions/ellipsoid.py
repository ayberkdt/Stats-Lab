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

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.numerics.linalg import (
    cholesky,
    inverse_spd,
    matmul,
    matvec,
    symmetric_eigen,
    symmetrize,
    transpose,
)
from uncertis.stats.distributions import ChiSquare
from uncertis.stats.multivariate import gaussian_ball_probability

__all__ = [
    "Ellipsoid",
    "EllipsoidProbability",
    "EllipsoidSpecificRisk",
    "ellipsoid_probability",
    "ellipsoid_specific_risk",
]

_RESCALE_LIMIT = 1.0e150
_EPS = 2.0**-52
# ``1 - P`` is kept while the error of ``P`` leaves it a relative accuracy of
# ``1 / _RESOLVED_RELATIVE``; below that the upper tails are summed directly.
_RESOLVED_RELATIVE = 1.0e10

Vec = tuple[float, ...]
Mat = tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-CONF-060")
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


@_equation("EQ-MEAS-CONF-060")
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

    @_equation("EQ-MEAS-CONF-060")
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
    @_equation("EQ-MEAS-CONF-060")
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
    @_equation("EQ-MEAS-CONF-060")
    def dimension(self) -> int:
        """Return the number of components ``k``.

        Returns:
            The dimension.

        References:
            [EQ-MEAS-CONF-060]. No mathematical equation is evaluated.

        """
        return len(self.center)

    @_equation("EQ-MEAS-CONF-060")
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


@_equation("EQ-MEAS-CONF-060")
@_source("REF-RUBEN-1962", where=None, relation="background")
@_scientific_method(
    "uncertis.ellipsoid_probability",
    operation="engineering.risk.gaussian_region_probability",
)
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
        risk_resolution: Absolute error that ``consumer_risk`` may carry.
            The consumer's risk is summed directly from the upper tails of
            the chi-square mixture, so it keeps its relative accuracy down to
            the smallest representable risk; this value is the estimated
            truncation of that sum (a geometric extrapolation of the last
            terms, not a bound). If the sum did not settle within
            ``max_terms`` the risk is ``1 - P`` and the value is the larger
            of the rounding of ``1`` and ``error_bound``.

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
    risk_resolution: float = 0.0


@_equation("EQ-MEAS-CONF-061")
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


@_equation("EQ-MEAS-CONF-060")
@_source("REF-RUBEN-1962", where=None, relation="background")
def _ball_upper_tail(
    mean: Vec,
    covariance: Mat,
    radius: float,
    *,
    tolerance: float,
    max_terms: int,
) -> tuple[float, float, bool]:
    """Return ``P(|X| > R)`` for ``X ~ N(mean, covariance)`` as a sum of upper tails.

    The squared norm is the mixture ``sum_k a_k beta chi2_(n+2k)`` with
    non-negative weights ``a_k`` of the series used by
    :func:`uncertis.stats.multivariate.gaussian_ball_probability`
    [REF-RUBEN-1962]; the complement of the ball is the same mixture of
    chi-square upper tails, a sum of non-negative terms with no subtraction
    from one [EQ-MEAS-CONF-060].

    Args:
        mean: Mean of ``X``.
        covariance: Symmetric positive definite covariance.
        radius: Positive radius.
        tolerance: Relative size below which the last terms must stay.
        max_terms: Largest number of series terms.

    Returns:
        The probability of the complement, an estimate of the truncation
        error and whether the terms had settled (five successive terms below
        ``tolerance`` times the sum, each smaller than its predecessor, with
        a ratio below 0.9).

    References:
        [EQ-MEAS-CONF-060], [REF-RUBEN-1962].

    """
    values, vectors = symmetric_eigen(covariance)
    size = len(values)
    rotated = tuple(
        math.fsum(vectors[row][col] * mean[row] for row in range(size))
        for col in range(size)
    )
    shifts_sq = tuple(a * a / lam for a, lam in zip(rotated, values, strict=True))
    beta = values[0]
    ratios = tuple(max(0.0, 1.0 - beta / lam) for lam in values)
    log_a0 = 0.5 * math.fsum(math.log(beta / lam) for lam in values) - 0.5 * math.fsum(
        shifts_sq
    )
    argument = radius * radius / beta
    powers = [1.0] * size
    scaled = [1.0]
    log_shift = 0.0
    d_terms: list[float] = []
    terms: list[float] = []
    for k in range(max_terms):
        if k > 0:
            powers_next = [p * r for p, r in zip(powers, ratios, strict=True)]
            d_k = math.fsum(
                0.5 * pn + 0.5 * k * s * (1.0 - r) * p
                for pn, p, r, s in zip(
                    powers_next, powers, ratios, shifts_sq, strict=True
                )
            )
            powers = powers_next
            d_terms.append(d_k)
            value = (
                math.fsum(d_terms[j - 1] * scaled[k - j] for j in range(1, k + 1)) / k
            )
            scaled.append(value)
            if value > _RESCALE_LIMIT:
                scaled = [v / _RESCALE_LIMIT for v in scaled]
                log_shift += math.log(_RESCALE_LIMIT)
        weight = (
            math.exp(math.log(scaled[k]) + log_a0 + log_shift)
            if scaled[k] > 0.0
            else 0.0
        )
        terms.append(weight * float(ChiSquare(float(size + 2 * k)).sf(argument)))
        if k >= 5:
            total = math.fsum(terms)
            recent = terms[-6:]
            pairs = list(zip(recent, recent[1:], strict=False))
            ratio = max((b / a if a > 0.0 else 0.0) for a, b in pairs)
            if (
                total > 0.0
                and ratio < 0.9
                and all(x <= tolerance * total for x in recent[1:])
                and all(b <= a for a, b in pairs)
            ):
                return total, terms[-1] * ratio / (1.0 - ratio), True
    return math.fsum(terms), math.inf, False


@_equation("EQ-MEAS-CONF-061")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1.1 and 9.3.2, Eq. (4)",
    review="equation_read",
    relation="background",
    note=(
        "Uses the guide's conditional conformance event with an ellipsoidal "
        "tolerance set."
    ),
)
@_scientific_method(
    "uncertis.ellipsoid_specific_risk", operation="engineering.conformity.specific_risk"
)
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
    :func:`ellipsoid_probability` [EQ-MEAS-CONF-061]. When that probability
    leaves ``1 - P`` without a relative accuracy of ``1e-10`` (its truncation
    bound or the rounding of one exceeds ``1e-10`` times the risk), the
    consumer's risk is not ``1 - P``: it is summed directly from the upper
    tails of the same chi-square mixture, so risks far below ``1e-16`` keep
    their relative accuracy.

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
        [EQ-MEAS-CONF-061], [REF-JCGM-106-2012, Sections 7.1.1 and 9.3.2, Eq. (4)].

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
    risk, resolution = 1.0 - p.probability, max(_EPS, p.error_bound)
    if risk <= _RESOLVED_RELATIVE * resolution:
        lower = cholesky(tolerance_region.matrix)
        g = transpose(lower)
        d = tuple(a - b for a, b in zip(m, tolerance_region.center, strict=True))
        cov_u = symmetrize(matmul(matmul(g, s), lower), name="covariance")
        tail, truncation, settled = _ball_upper_tail(
            matvec(g, d),
            cov_u,
            math.sqrt(tolerance_region.level),
            tolerance=series_tolerance,
            max_terms=max_terms,
        )
        if settled:
            risk, resolution = tail, truncation + 4.0 * _EPS * tail
    return EllipsoidSpecificRisk(
        m,
        symmetrize(s, name="posterior_covariance"),
        p.probability,
        risk,
        p.probability,
        None if acceptance is None else acceptance.contains(y),
        p.error_bound,
        resolution,
    )
