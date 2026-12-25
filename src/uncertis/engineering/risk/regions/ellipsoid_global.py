"""Global risks and guard bands of an ellipsoidal acceptance region in k components.

A true value ``q ~ N(mu, Sigma_q)`` in ``R^k`` is read as ``y = q + e`` with
``e ~ N(0, Sigma_e)`` independent of ``q``. The item conforms when ``q`` lies
in the tolerance ellipsoid ``T`` and is accepted when ``y`` lies in the
acceptance ellipsoid ``A``, both of :class:`uncertis.engineering.risk.Ellipsoid`. The
module completes :mod:`uncertis.engineering.risk.regions.ellipsoid`, which gives the
specific risks of one reading, with the global risks over the whole process
and the guard band that meets a target consumer's risk (derived here).

*Global risks.* ``P(accept) = P(y in A)`` and ``P(conform) = P(q in T)`` are
ellipsoid probabilities of ``N(mu, Sigma_q + Sigma_e)`` and ``N(mu, Sigma_q)``
[EQ-MEAS-CONF-060]. With ``f_y`` the density of ``y`` and ``p(y) = P(q in T |
y)`` of [EQ-MEAS-CONF-061], the consumer's risk is the integral over the
accepted readings of ``f_y (1 - p)`` and the producer's the integral over the
rejected readings of ``f_y p`` [EQ-MEAS-CONF-070]. Each is integrated over its
own region: the differences ``P(accept) - int_A f_y p`` and ``P(conform) -
int_A f_y p`` lose every digit once a risk is below about ``1e-12``, and a
fixed radial rule cannot resolve the step of ``p`` at the boundary. The
complement ``1 - p`` is the same chi-square mixture as ``p`` with upper tails
in place of distribution functions, a sum of non-negative terms. The
accepted-and-conforming probability is then ``P(accept) - consumer`` or
``P(conform) - producer``, whichever subtracts the smaller risk.

*One integral for two risks.* The two risks differ by the difference of the
two exact probabilities, ``consumer - producer = P(accept) - P(conform)``
(``P(accept) = joint + consumer`` and ``P(conform) = joint + producer``). The
sign of that gap says which risk is the smaller one. When the plain rule does
not resolve the smaller risk, only the smaller risk is integrated directly;
the larger one is the smaller plus the absolute gap, a sum of non-negative
numbers with no cancellation, as long as the truncation bounds and the
rounding of the two probabilities are a small share of the convergence target
times the larger risk. Otherwise the larger risk is integrated directly as
well. This keeps a risk of ordinary size, whose integral over a wide
acceptance region is expensive and whose plain value is not resolved, from
spending the evaluations of a negligible risk, and it keeps the angular error
of the larger risk out of the larger risk (it enters only through the
smaller). Within a direct integral the rays are integrated in the order of
decreasing mass and a ray whose integral is below a small share of the radial
tolerance times the mean ray is integrated to an absolute floor instead of a
relative tolerance of its own, so that the directions that carry no mass cost
one coarse pass.

*The outer integral.* With ``M_A = L L'`` the map ``y = c + sqrt(h) r L^-T w``
takes the unit ball to ``A``, so each risk becomes a radial integral over
``r`` (``(0, 1)`` for the consumer, ``(1, inf)`` for the producer) and an
integral over the unit sphere of ``w``, which is evaluated by
Gauss-Legendre rules in the colatitudes ``theta_1, ..., theta_(k-2)`` with
their sine powers and the equally spaced rule in the last, periodic angle; the
integrand is smooth in the angles, so the error falls geometrically with the
order. Along a ray the posterior mean ``K y + b`` reaches the boundary of
``T`` at the roots of a quadratic in ``r`` and ``p`` changes from one to zero
across them; the radial range is split at the roots and each piece is
integrated adaptively with an error estimate. The conformance probability at
each node is the chi-square mixture of [EQ-MEAS-CONF-060] with the
eigen-decomposition and the chi-square values shared by all nodes, because
the posterior covariance does not depend on the reading and the mixture
argument is fixed. The mixture of a posterior covariance that is a multiple
of ``M_T^-1`` has the weights of a Poisson law and needs about ``|u|^2 /
(2 s^2)`` terms (``|u|`` the distance of the posterior mean to the centre of
``T`` in the metric of ``T`` and ``s`` the posterior standard deviation in
that metric), so a measurement error small against the region is slow and
may reach ``max_terms``, in which case ``converged`` is false. The density
integrated by a fixed Gauss-Legendre rule over ``A`` against the exact
``P(accept)`` is returned as ``cubature_check``, a cheap indicator that sees
only the smooth part of the integrand. The error of the risks is estimated by
the radial error estimates, by an estimate of the series truncation (the
largest relative bound at a node that carries mass) and by the difference to
the angular rule that keeps every other node of the periodic angle (or, on
request, to a rule with three quarters of the nodes); these are estimates and
not bounds.

*Guard band.* The acceptance region ``A(g)`` is the base ellipsoid with its
semi-axes multiplied by ``g``. The consumer's risk increases and the
producer's risk decreases with ``g`` (the region grows and the integrand is
positive), so the factor that meets a target consumer's risk is the root of a
monotone function, found by Brent's method [EQ-MEAS-CONF-071]. At ``k = 1``
the result equals the scalar global risks of
:func:`uncertis.engineering.risk.global_conformity_risks`.

References:
    [EQ-MEAS-CONF-060], [EQ-MEAS-CONF-061], [EQ-MEAS-CONF-070],
    [EQ-MEAS-CONF-071], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4],
    [REF-RUBEN-1962].

"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.engineering.risk.regions.ellipsoid import (
    Ellipsoid,
    _posterior,
    _spd,
    _vector,
    ellipsoid_probability,
)
from uncertis.numerics import integrate
from uncertis.numerics.linalg import (
    cholesky,
    inverse_spd,
    matmul,
    matvec,
    symmetric_eigen,
    symmetrize,
    transpose,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "EllipsoidGlobalRisks",
    "EllipsoidGuardBand",
    "ellipsoid_global_risks",
    "ellipsoid_guard_band",
    "scale_ellipsoid",
]

Vec = tuple[float, ...]
Mat = tuple[tuple[float, ...], ...]
_RESCALE_LIMIT = 1.0e150
_RISK_TARGET = 1e-8
_PLAIN_TARGET = 1e-9
"""Relative error, against the smaller risk, below which the plain polar rule is kept.

The plain rule integrates ``f_y p`` over ``A`` with a fixed number of radial
nodes and subtracts from ``P(accept)``. The change of the integral when the
number of radial nodes is cut by an eighth is compared with the smaller risk;
on the disc cases of the tests the relative error of the plain rule is at most
three times that change, so it stays below ``1e-8`` when the change is below
``1e-9`` of the smaller risk.
"""


_MAX_EVALUATIONS = 20_000
"""Default largest number of kernel evaluations of the direct risk integrals."""

_IDENTITY_FRACTION = 0.1
"""Share of the convergence target that the larger risk may spend on the identity.

The risks satisfy ``consumer - producer = P(accept) - P(conform)``, so the larger
one is the smaller one plus the absolute difference of the two exact
probabilities. The identity is used for the larger risk when the error bounds
and the rounding of those two probabilities are at most this fraction of the
convergence target times the larger risk.
"""

_FLOOR_FRACTION = 1e-2
"""Share of an average ray of the radial tolerance that one ray may leave undone.

A ray whose integral is below the radial tolerance times this fraction of the
running mean over the rays of the same risk has no effect on the risk to the
accuracy asked for and is integrated to that absolute floor instead of to a
relative tolerance of its own.
"""

_EPSILON = 2.220446049250313e-16
"""Double precision unit roundoff times two (the spacing of the numbers near one)."""

_PLAIN_ORDER = 16
"""Radial order below which the plain rule is used without a check.

A caller who asks for fewer nodes than the default asks for a coarse and cheap
rule, whose accuracy is tied to the order [EQ-MEAS-CONF-070].
"""


@_equation("EQ-MEAS-CONF-070")
def _plain_check_order(radial_order: int) -> int:
    """Return the number of radial nodes of the check of the plain rule.

    Args:
        radial_order: Number of radial nodes of the plain rule.

    Returns:
        The order cut by an eighth (at least one node fewer, at least two).

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation of the registry is
        evaluated beyond the choice of a node count.

    """
    return max(2, radial_order - max(1, radial_order // 8))


@_equation("EQ-MEAS-CONF-070")
def _radial_tolerance(radial_order: int) -> float:
    """Return the relative tolerance of the radial integrals for an order.

    Args:
        radial_order: The order requested by the caller, at least 2.

    Returns:
        ``10^(-(order + 2)/2)`` bounded below by ``1e-12``: the default order
        16 asks for ``1e-9``, order 6 for ``1e-4``, so that the order keeps
        its role of trading accuracy for work.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation of the registry is
        evaluated beyond the choice of a tolerance.

    """
    return float(max(1e-12, 10.0 ** (-(radial_order + 2) / 2.0)))


@_equation("EQ-MEAS-CONF-070")
def _plain_suffices(
    problem: _Problem,
    region: Ellipsoid,
    joint: float,
    smallest: float,
    radial_order: int,
    angular_order: int,
) -> bool:
    """Return whether the plain polar rule resolves the smaller risk.

    Args:
        problem: The problem.
        region: Acceptance ellipsoid.
        joint: ``int_A f_y p`` by the plain rule.
        smallest: The smaller of the two risks formed from ``joint``.
        radial_order: Radial nodes of the plain rule.
        angular_order: Angular nodes of the plain rule.

    Returns:
        True when the order is below ``_PLAIN_ORDER`` (a coarse rule was
        asked for) or when the integral changes by at most
        ``_PLAIN_TARGET * smallest`` if the radial nodes are cut by an eighth.

    References:
        [EQ-MEAS-CONF-070].

    """
    if radial_order < _PLAIN_ORDER:
        return True
    if smallest <= 0.0:
        return False
    coarse = _plain_check_order(radial_order)
    check = problem.integrate(region, coarse, angular_order)[1]
    return abs(check - joint) <= _PLAIN_TARGET * smallest


@_equation("EQ-MEAS-CONF-070")
def _slot_of(
    direct: _DirectRisks, producer: bool
) -> tuple[float, float, float, float, bool]:
    """Return the entries of one risk of a direct integration.

    Args:
        direct: The result of the direct integrals.
        producer: True for the producer's risk, false for the consumer's.

    Returns:
        The risk, its radial error estimate, its series error estimate, its
        angular difference and whether all of its rays were integrated.

    References:
        [EQ-MEAS-CONF-070].

    """
    if producer:
        return (
            direct.producer,
            direct.producer_radial,
            direct.producer_series,
            direct.producer_angular,
            direct.producer_complete,
        )
    return (
        direct.consumer,
        direct.consumer_radial,
        direct.consumer_series,
        direct.consumer_angular,
        direct.consumer_complete,
    )


@_equation("EQ-MEAS-CONF-071")
@_scientific_method(
    "uncertis.scale_ellipsoid", operation="engineering.risk.region_scaling"
)
def scale_ellipsoid(ellipsoid: Ellipsoid, factor: float) -> Ellipsoid:
    """Return the ellipsoid with every semi-axis multiplied by ``factor``.

    Args:
        ellipsoid: The base region.
        factor: Positive scale ``g``.

    Returns:
        The ellipsoid with the same centre and shape matrix and the level
        multiplied by ``g^2``.

    Raises:
        ValueError: If ``factor`` is not positive and finite.

    References:
        [EQ-MEAS-CONF-071]. No mathematical equation is evaluated beyond the
        scaling of the level.

    """
    g = float(factor)
    if not math.isfinite(g) or g <= 0.0:
        raise ValueError("factor must be positive and finite")
    return Ellipsoid(ellipsoid.center, ellipsoid.matrix, ellipsoid.level * g * g)


@lru_cache(maxsize=16)
@_equation("EQ-MEAS-CONF-070")
def _gegenbauer_rule(
    order: int, lam: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss rule for the weight ``(1 - t^2)^(lam - 1/2)`` on ``[-1, 1]``.

    The nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix
    with off-diagonal entries ``b_n^2 = n (n + 2 lam - 1) / (4 (n + lam)
    (n + lam - 1))`` and the weights are ``mu_0`` times the squared first
    components of the eigenvectors, ``mu_0 = sqrt(pi) Gamma(lam + 1/2) /
    Gamma(lam + 1)`` (a classical construction that was not read; the rule is
    checked by its exactness on monomials).

    Args:
        order: Number of nodes.
        lam: Gegenbauer parameter, positive (``1/2`` gives Legendre).

    Returns:
        Nodes in ascending order and weights.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation of the registry is
        evaluated beyond the quadrature rule.

    """
    jacobi = [[0.0] * order for _ in range(order)]
    for n in range(1, order):
        b = math.sqrt(n * (n + 2.0 * lam - 1.0) / (4.0 * (n + lam) * (n + lam - 1.0)))
        jacobi[n][n - 1] = jacobi[n - 1][n] = b
    values, vectors = symmetric_eigen(tuple(tuple(r) for r in jacobi))
    mu0 = math.sqrt(math.pi) * math.gamma(lam + 0.5) / math.gamma(lam + 1.0)
    return tuple(values), tuple(mu0 * vectors[0][i] ** 2 for i in range(order))


@lru_cache(maxsize=8)
@_equation("EQ-MEAS-CONF-070")
def _sphere_rule(k: int, n_theta: int, n_phi: int) -> tuple[tuple[Vec, float], ...]:
    """Return a product rule for the unit sphere of ``R^k``.

    The unit vector is ``w_i = t_i prod_(j<i) sqrt(1 - t_j^2)`` for
    ``i = 1, ..., k - 2`` followed by the cosine and the sine of a periodic
    angle times the same product; the surface measure is
    ``prod (1 - t_i^2)^((k - i - 2) / 2) dt_i dphi`` (derived here by
    splitting off one coordinate at a time). Each ``t_i`` uses the Gauss rule
    for its weight and ``phi`` the equally spaced rule.

    Args:
        k: Dimension of the space, at least 1.
        n_theta: Nodes of each ``t_i`` rule.
        n_phi: Nodes of the periodic angle (``k >= 2``).

    Returns:
        Pairs of a unit vector and a weight; the weights sum to the surface
        area of the sphere (2 for ``k = 1``, where the sphere is two points).

    References:
        [EQ-MEAS-CONF-070]. Checked by the total weight and the moments of
        low degree.

    """
    if k == 1:
        return (((-1.0,), 1.0), ((1.0,), 1.0))
    partial: list[tuple[Vec, float, float]] = [((), 1.0, 1.0)]
    for i in range(1, k - 1):
        nodes, weights = _gegenbauer_rule(n_theta, (k - i - 1) / 2.0)
        grown: list[tuple[Vec, float, float]] = []
        for coords, weight, sine in partial:
            for t, wt in zip(nodes, weights, strict=True):
                grown.append(
                    ((*coords, sine * t), weight * wt, sine * math.sqrt(1.0 - t * t))
                )
        partial = grown
    rule: list[tuple[Vec, float]] = []
    for coords, weight, sine in partial:
        for j in range(n_phi):
            phi = 2.0 * math.pi * (j + 0.5) / n_phi
            rule.append(
                (
                    (*coords, sine * math.cos(phi), sine * math.sin(phi)),
                    weight * 2.0 * math.pi / n_phi,
                )
            )
    return tuple(rule)


class _Kernel:
    """The conformance probability ``P(q in T | y)`` for many readings.

    The posterior of ``q`` given ``y`` is ``N(K y + b, S)`` with the same
    ``S`` for every reading, so the eigen-decomposition of ``L' S L`` and the
    chi-square values of the mixture are computed once and only the weights of
    the mixture depend on the reading.

    References:
        [EQ-MEAS-CONF-060], [EQ-MEAS-CONF-061].

    """

    @_equation("EQ-MEAS-CONF-060")
    def __init__(
        self,
        region: Ellipsoid,
        post_cov: Mat,
        gain: Mat,
        shift: Vec,
        tolerance: float,
        max_terms: int,
    ) -> None:
        """Prepare the shared quantities.

        Args:
            region: Tolerance ellipsoid ``T``.
            post_cov: Posterior covariance ``S``.
            gain: Matrix ``K`` of the posterior mean ``K y + b``.
            shift: Vector ``b``.
            tolerance: Relative truncation tolerance.
            max_terms: Largest number of mixture terms.

        References:
            [EQ-MEAS-CONF-060]. No mathematical equation is evaluated beyond
            the factorisations that prepare it.

        """
        lower = cholesky(region.matrix)
        g = transpose(lower)
        cov_u = symmetrize(matmul(matmul(g, post_cov), lower), name="covariance")
        values, vectors = symmetric_eigen(cov_u)
        vt_g = matmul(transpose(vectors), g)
        self.size = region.dimension
        self.values = tuple(values)
        self.map = matmul(vt_g, gain)
        self.offset = matvec(
            vt_g, tuple(b - c for b, c in zip(shift, region.center, strict=True))
        )
        beta = self.values[0]
        self.ratios = tuple(max(0.0, 1.0 - beta / lam) for lam in self.values)
        self.log_a0_base = 0.5 * math.fsum(math.log(beta / lam) for lam in self.values)
        self.argument = region.level / beta
        self.tolerance = tolerance
        self.max_terms = max_terms
        self._cdfs: list[float] = []
        self._sfs: list[float] = []
        self.terms = 0
        self.isotropic = max(self.ratios) == 0.0

    @_equation("EQ-MEAS-CONF-060")
    def _cdf(self, index: int) -> float:
        """Return ``P(chi2_(k + 2 index) <= argument)``, computed once.

        Args:
            index: Number of the mixture term.

        Returns:
            The chi-square distribution function.

        References:
            [EQ-MEAS-CONF-060].

        """
        while len(self._cdfs) <= index:
            dof = float(self.size + 2 * len(self._cdfs))
            self._cdfs.append(float(ChiSquare(dof).cdf(self.argument)))
        return self._cdfs[index]

    @_equation("EQ-MEAS-CONF-060")
    def _sf(self, index: int) -> float:
        """Return ``P(chi2_(k + 2 index) > argument)``, computed once.

        Args:
            index: Number of the mixture term.

        Returns:
            The chi-square survival function, an upper tail that keeps its
            relative accuracy.

        References:
            [EQ-MEAS-CONF-060].

        """
        while len(self._sfs) <= index:
            dof = float(self.size + 2 * len(self._sfs))
            self._sfs.append(float(ChiSquare(dof).sf(self.argument)))
        return self._sfs[index]

    @_equation("EQ-MEAS-CONF-060")
    @_source("REF-RUBEN-1962", where=None, relation="background")
    def _weights(self, reading: Sequence[float], fast: bool) -> Iterator[float]:
        """Yield the mixture weights ``a_0, a_1, ...`` of a reading.

        When the posterior covariance is a multiple of the shape of the
        tolerance region in every direction (all ratios zero) the mixture is
        the Poisson law of mean ``(1/2) sum shifts`` and the weights are
        formed from their logarithm; otherwise they follow the recurrence of
        [REF-RUBEN-1962].

        Args:
            reading: The reading ``y``.
            fast: Use the Poisson stream for an isotropic mixture (the
                recurrence otherwise, whose cost grows with the square of the
                number of terms).

        Yields:
            The weights, at most ``max_terms`` of them.

        References:
            [EQ-MEAS-CONF-060], [REF-RUBEN-1962].

        """
        rotated = [
            self.offset[i]
            + math.fsum(self.map[i][j] * reading[j] for j in range(self.size))
            for i in range(self.size)
        ]
        shifts = tuple(a * a / lam for a, lam in zip(rotated, self.values, strict=True))
        if self.isotropic and fast:
            mean = 0.5 * math.fsum(shifts)
            log_mean = math.log(mean) if mean > 0.0 else -math.inf
            for index in range(self.max_terms):
                if mean > 0.0:
                    self.terms += 1
                    yield math.exp(index * log_mean - mean - math.lgamma(index + 1.0))
                else:
                    self.terms += 1
                    yield 1.0 if index == 0 else 0.0
            return
        log_a0 = self.log_a0_base - 0.5 * math.fsum(shifts)
        coefficients = tuple(
            sh * (1.0 - r) for sh, r in zip(shifts, self.ratios, strict=True)
        )
        powers = [1.0] * self.size
        scaled = [1.0]
        log_shift = 0.0
        d_terms: list[float] = []
        for index in range(self.max_terms):
            if index > 0:
                nxt = [p * r for p, r in zip(powers, self.ratios, strict=True)]
                d_k = 0.5 * (sum(nxt) + index * sum(map(mul, coefficients, powers)))
                powers = nxt
                d_terms.append(d_k)
                term = sum(map(mul, d_terms, reversed(scaled))) / index
                scaled.append(term)
                if term > _RESCALE_LIMIT:
                    scaled = [v / _RESCALE_LIMIT for v in scaled]
                    log_shift += math.log(_RESCALE_LIMIT)
            self.terms += 1
            yield (
                math.exp(math.log(scaled[index]) + log_a0 + log_shift)
                if scaled[index] > 0.0
                else 0.0
            )

    @_equation("EQ-MEAS-CONF-060")
    @_equation("EQ-MVN-BALL-001")
    def probability(
        self, reading: Sequence[float], fast: bool = False
    ) -> tuple[float, float, bool]:
        """Return ``P(q in T | y)`` with its truncation bound.

        Args:
            reading: The reading ``y``.
            fast: Use the Poisson stream for an isotropic mixture.

        Returns:
            The probability, the bound of the truncation error and whether the
            stopping rule was met.

        References:
            [EQ-MEAS-CONF-060], [EQ-MVN-BALL-001].

        """
        weight_sum = 0.0
        value = 0.0
        bound = 1.0
        cdfs = self._cdfs
        for index, weight in enumerate(self._weights(reading, fast)):
            if index + 1 >= len(cdfs):
                self._cdf(index + 1)
            weight_sum += weight
            value += weight * cdfs[index]
            bound = max(0.0, 1.0 - weight_sum) * cdfs[index + 1]
            if bound <= self.tolerance * value or (value == 0.0 and bound == 0.0):
                return min(1.0, value), bound, True
        return min(1.0, value), bound, False

    @_equation("EQ-MEAS-CONF-060")
    @_source("REF-RUBEN-1962", where=None, relation="background")
    def complement(self, reading: Sequence[float]) -> tuple[float, float, bool]:
        """Return ``P(q not in T | y)`` as a sum of upper tails, with a bound.

        The weights of the mixture sum to one, so the complement of the
        conformance probability is the same mixture of chi-square upper
        tails, ``sum_j a_j P(chi2_(k + 2 j) > x)``: a sum of non-negative
        terms with no subtraction from one, so a complement of ``1e-30``
        keeps its relative accuracy. The remaining terms are bounded by the
        remaining weights, which fall at least as fast as the ratio of the last
        two weights (and at least as fast as the largest ratio of the
        recurrence) once they decrease; the sum stops when that bound is a
        tenth of the series tolerance times the sum.

        Args:
            reading: The reading ``y``.

        Returns:
            The complement, a bound of the truncation error and whether the
            stopping rule was met (a complement below ``1e-300`` is returned
            as zero and counts as met).

        References:
            [EQ-MEAS-CONF-060], [REF-RUBEN-1962].

        """
        total = 0.0
        previous = 0.0
        cap = max(self.ratios)
        tail = math.inf
        sfs = self._sfs
        for index, weight in enumerate(self._weights(reading, True)):
            if index >= len(sfs):
                self._sf(index)
            total += weight * sfs[index]
            if previous > 0.0 and weight < previous:
                ratio = max(weight / previous, cap)
                tail = weight * ratio / (1.0 - ratio) if ratio < 1.0 else math.inf
                if tail <= 0.1 * self.tolerance * total or (
                    total == 0.0 and tail <= 1e-300
                ):
                    return total, tail, True
            previous = weight
        return total, tail, False


@dataclass(frozen=True)
class EllipsoidGlobalRisks:
    """Global risks of an ellipsoidal acceptance region.

    Args:
        consumer_risk: ``P(accept and not conform)``.
        producer_risk: ``P(reject and conform)``.
        probability_accept: ``P(y in A)``.
        probability_conform: ``P(q in T)``.
        accept_and_conform: ``P(y in A and q in T)`` by the cubature.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the item is never accepted).
        cubature_check: ``|int_A f_y - P(accept)|`` on the nodes of the
            cubature, a cheap indicator that sees only the smooth part of the
            integrand and can be far below the true error.
        error_estimate: Estimated absolute error of the two risks together:
            the radial and series estimates plus the larger of the
            difference to the angular rule with every other node of the
            periodic angle (a free by-product, zero for ``k = 1``) and, when
            requested, the difference to a rule with three quarters of the
            nodes per axis. An estimate and not a bound; it overstates the
            error of the finer rule.
        series_error_bound: Sum of the estimated truncation errors of the
            mixtures in the two risk integrals (the largest relative bound at
            a node that carries mass, times the integral). The truncation
            bounds of the two exact probabilities are not included; they
            only enter ``converged``.
        nodes: Number of evaluations of the conformance probability.
        converged: Whether the exact probabilities settled, every radial
            integral converged and, for each risk, the radial error estimate
            plus the series error estimate is below ``1e-8`` times the risk
            (``10 tol`` for a radial order below 16).
            It is false when the series reached ``max_terms`` and when the
            direct integrals needed more than ``max_evaluations`` (the best
            supported non-negative values are then returned).
        radial_error_estimate: Sum over the two risks of the estimated
            absolute error of the radial integrals, weighted by the angular
            rule (``nan`` for results of older callers).

    References:
        [EQ-MEAS-CONF-070].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_conform: float
    accept_and_conform: float
    conditional_consumer_risk: float
    cubature_check: float
    error_estimate: float
    series_error_bound: float
    nodes: int
    converged: bool
    radial_error_estimate: float = math.nan


@dataclass(frozen=True)
class _DirectRisks:
    """The two risks integrated over their own regions, with error estimates.

    Args:
        consumer: ``P(accept and not conform)``.
        producer: ``P(reject and conform)``.
        consumer_radial: Radial error estimate of ``consumer``.
        producer_radial: Radial error estimate of ``producer``.
        consumer_series: Series truncation estimate of ``consumer``.
        producer_series: Series truncation estimate of ``producer``.
        evaluations: Number of evaluations of the conformance probability.
        consumer_angular: Difference of ``consumer`` to the rule that keeps
            every other node of the periodic angle (zero for ``k = 1``).
        producer_angular: The same for ``producer``.
        consumer_complete: Whether every ray of the consumer's risk was
            integrated; false when ``max_evaluations`` was exceeded, in which
            case ``consumer`` is the sum over the rays done (a lower bound of
            the rule's value, the integrand being non-negative).
        producer_complete: The same for ``producer``.

    References:
        [EQ-MEAS-CONF-070].

    """

    consumer: float
    producer: float
    consumer_radial: float
    producer_radial: float
    consumer_series: float
    producer_series: float
    evaluations: int
    consumer_angular: float
    producer_angular: float
    consumer_complete: bool = True
    producer_complete: bool = True


@_equation("EQ-MEAS-CONF-070")
def _log_density_parts(cov: Mat) -> tuple[Mat, float]:
    """Return the inverse of a covariance and the log of its normalizer.

    Args:
        cov: Symmetric positive definite ``k`` by ``k`` covariance.

    Returns:
        ``(Sigma^-1, -log((2 pi)^(k/2) sqrt(det Sigma)))``.

    References:
        [EQ-MEAS-CONF-070]. The Gaussian density normalizer.

    """
    k = len(cov)
    lower = cholesky(cov)
    log_det = 2.0 * math.fsum(math.log(lower[i][i]) for i in range(k))
    return inverse_spd(cov), -0.5 * (k * math.log(2.0 * math.pi) + log_det)


@_equation("EQ-MEAS-CONF-070")
def _check_orders(radial_order: int, angular_order: int) -> None:
    """Validate the orders of the cubature.

    Args:
        radial_order: Radial nodes.
        angular_order: Colatitude nodes.

    Raises:
        ValueError: If an order is not an integer of at least 2.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation is evaluated.

    """
    for name, value in (
        ("radial_order", radial_order),
        ("angular_order", angular_order),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{name} must be an integer of at least 2")


class _Problem:
    """The validated inputs shared by the risks and the guard band.

    References:
        [EQ-MEAS-CONF-070].

    """

    @_equation("EQ-MEAS-CONF-070")
    @_equation("EQ-MEAS-CONF-061")
    def __init__(
        self,
        tolerance: Ellipsoid,
        prior_mean: Sequence[float],
        prior_covariance: Sequence[Sequence[float]],
        error_covariance: Sequence[Sequence[float]],
        series_tolerance: float,
        max_terms: int,
    ) -> None:
        """Validate and prepare the inputs.

        Args:
            tolerance: Tolerance ellipsoid ``T``.
            prior_mean: Mean ``mu`` of the true values.
            prior_covariance: Covariance ``Sigma_q``.
            error_covariance: Covariance ``Sigma_e`` of the reading error.
            series_tolerance: Relative truncation tolerance of the mixtures.
            max_terms: Largest number of mixture terms.

        Raises:
            ValueError: If a size is wrong or a covariance is not symmetric
                positive definite.

        References:
            [EQ-MEAS-CONF-070], [EQ-MEAS-CONF-061].

        """
        k = tolerance.dimension
        self.tolerance = tolerance
        self.size = k
        self.mean = _vector(prior_mean, "prior_mean", k)
        self.sq = _spd(prior_covariance, "prior_covariance", k)
        self.se = _spd(error_covariance, "error_covariance", k)
        self.sy = symmetrize(
            tuple(
                tuple(self.sq[i][j] + self.se[i][j] for j in range(k)) for i in range(k)
            ),
            name="reading covariance",
        )
        post_cov, gain, shift = _posterior(self.mean, self.sq, self.se)
        self.gain = gain
        self.shift = shift
        self.kernel = _Kernel(
            tolerance, post_cov, gain, shift, series_tolerance, max_terms
        )
        self.series_tolerance = series_tolerance
        self.max_terms = max_terms
        self.precision, self.log_norm = _log_density_parts(self.sy)

    @_equation("EQ-MEAS-CONF-070")
    def density(self, y: Sequence[float]) -> float:
        """Return the density of the reading ``y``.

        Args:
            y: A point of ``R^k``.

        Returns:
            ``N(mu, Sigma_q + Sigma_e)`` at ``y``.

        References:
            [EQ-MEAS-CONF-070].

        """
        d = tuple(a - b for a, b in zip(y, self.mean, strict=True))
        pd = matvec(self.precision, d)
        quad = math.fsum(a * b for a, b in zip(d, pd, strict=True))
        return math.exp(self.log_norm - 0.5 * quad)

    @_equation("EQ-MEAS-CONF-070")
    def integrate(
        self, acceptance: Ellipsoid, radial_order: int, angular_order: int
    ) -> tuple[float, float, float, bool, int]:
        """Integrate the density and the conformance probability over ``A``.

        Args:
            acceptance: Acceptance ellipsoid.
            radial_order: Gauss-Legendre nodes in the radius.
            angular_order: Gauss-Legendre nodes in each colatitude (the
                periodic angle uses twice as many).

        Returns:
            ``(int_A f_y, int_A f_y p, sum of weighted truncation bounds,
            converged, nodes)`` with ``p = P(q in T | y)``.

        References:
            [EQ-MEAS-CONF-070].

        """
        k = self.size
        lower = cholesky(acceptance.matrix)
        # y - c = sqrt(h) r L^-T w; the columns of L^-T are solved by the
        # triangular inverse of L'
        inv_lt = transpose(_inverse_lower(lower))
        radius = math.sqrt(acceptance.level)
        det_b = 1.0 / math.prod(lower[i][i] for i in range(k))
        scale = radius**k * det_b
        r_nodes, r_weights = _legendre_rule(radial_order)
        radial = tuple(
            (0.5 * (x + 1.0), 0.5 * w) for x, w in zip(r_nodes, r_weights, strict=True)
        )
        sphere = _sphere_rule(k, angular_order, 2 * angular_order)
        total_f = total_p = bound_sum = 0.0
        converged = True
        count = 0
        for w_vec, w_ang in sphere:
            direction = matvec(inv_lt, w_vec)
            for r, w_rad in radial:
                y = tuple(
                    c + radius * r * d
                    for c, d in zip(acceptance.center, direction, strict=True)
                )
                weight = scale * w_ang * w_rad * r ** (k - 1)
                f = self.density(y)
                count += 1
                if f * weight == 0.0:
                    continue
                p, bound, ok = self.kernel.probability(y)
                total_f += weight * f
                total_p += weight * f * p
                bound_sum += weight * f * bound
                converged = converged and ok
        return total_f, total_p, bound_sum, converged, count

    @_equation("EQ-MEAS-CONF-070")
    def density_mass(
        self, acceptance: Ellipsoid, radial_order: int, angular_order: int
    ) -> float:
        """Integrate the density of the readings over ``A`` by the polar rule.

        Args:
            acceptance: Acceptance ellipsoid.
            radial_order: Gauss-Legendre nodes in the radius.
            angular_order: Gauss-Legendre nodes in each colatitude.

        Returns:
            ``int_A f_y`` on the nodes of the cubature, to be compared with
            the exact ``P(accept)``.

        References:
            [EQ-MEAS-CONF-070].

        """
        k = self.size
        lower = cholesky(acceptance.matrix)
        inv_lt = transpose(_inverse_lower(lower))
        radius = math.sqrt(acceptance.level)
        scale = radius**k / math.prod(lower[i][i] for i in range(k))
        r_nodes, r_weights = _legendre_rule(radial_order)
        radial = tuple(
            (0.5 * (x + 1.0), 0.5 * w) for x, w in zip(r_nodes, r_weights, strict=True)
        )
        total = 0.0
        for w_vec, w_ang in _sphere_rule(k, angular_order, 2 * angular_order):
            direction = matvec(inv_lt, w_vec)
            for r, w_rad in radial:
                y = tuple(
                    c + radius * r * d
                    for c, d in zip(acceptance.center, direction, strict=True)
                )
                total += scale * w_ang * w_rad * r ** (k - 1) * self.density(y)
        return total

    @_equation("EQ-MEAS-CONF-070")
    def ray_proxy(
        self,
        centre: Vec,
        radius: float,
        direction: Vec,
        weight: float,
        radii: Sequence[float],
    ) -> float:
        """Return a cheap measure of the mass of the integrand on one ray.

        Args:
            centre: Centre of the acceptance ellipsoid.
            radius: Square root of its level.
            direction: ``L^-T w`` of the ray.
            weight: Angular weight of the ray.
            radii: Radii ``r`` at which the density is sampled.

        Returns:
            ``weight`` times the largest value of ``r^(k-1) f_y`` at the radii.
            It only orders the rays of a risk, so that the rays with the
            largest mass are integrated first and the running total is a
            lower bound of the risk for the rays done later.

        References:
            [EQ-MEAS-CONF-070].

        """
        k = self.size
        best = 0.0
        for r in radii:
            y = tuple(
                c + radius * r * d for c, d in zip(centre, direction, strict=True)
            )
            best = max(best, r ** (k - 1) * self.density(y))
        return weight * best

    @_equation("EQ-MEAS-CONF-061")
    @_equation("EQ-MEAS-CONF-070")
    def risks(
        self,
        acceptance: Ellipsoid,
        angular_order: int,
        radial_tolerance: float,
        *,
        consumer: bool = True,
        producer: bool = True,
        max_evaluations: int | None = None,
    ) -> _DirectRisks:
        """Integrate the consumer's and producer's risks over their own regions.

        With the polar map of :meth:`integrate` the consumer's risk
        ``int_A f_y (1 - p)`` is a sum over the directions ``w`` of the radial
        integrals over ``r in (0, 1)`` and the producer's risk
        ``int_{R^k minus A} f_y p`` the same over ``r in (1, inf)``, where
        ``p = P(q in T | y)`` and ``1 - p`` is summed from upper tails
        [EQ-MEAS-CONF-070]. Neither integrand is a difference of nearly equal
        numbers. On each ray the posterior mean ``K y + b`` reaches the
        boundary of ``T`` at the roots of a quadratic in ``r``; the conformance
        probability changes from one to zero across them, so the radial range
        is split there and each piece is integrated adaptively, which places
        its nodes against the endpoint where the mass lies.

        The rays of one risk are integrated in the order of decreasing mass
        (:meth:`ray_proxy`). A ray is integrated to the relative tolerance, or
        to the absolute floor ``_FLOOR_FRACTION * radial_tolerance * m`` when
        that is larger, with ``m`` the mean over all rays of the total of the
        rays done so far; the floor is zero until a ray with mass is done. The
        rays whose integrals are below the floor therefore cost the first
        level of the rule only, and the sum of the errors they may leave is at
        most ``_FLOOR_FRACTION * radial_tolerance`` times the risk. The
        totals are summed in the order of the rays of the angular rule.

        Args:
            acceptance: Acceptance ellipsoid ``A``.
            angular_order: Gauss-Legendre nodes in each colatitude (the
                periodic angle uses twice as many).
            radial_tolerance: Relative tolerance of each radial integral.
            consumer: Integrate the consumer's risk.
            producer: Integrate the producer's risk.
            max_evaluations: Largest number of evaluations of the conformance
                kernel over the risks asked for; ``None`` for no limit. When
                it is exceeded the integration of that risk stops after the
                ray in hand.

        Returns:
            The two risks, the weighted radial error estimates, estimates of
            the weighted series truncation errors, the number of evaluations
            of the conformance kernel and, for each risk, whether all of its
            rays were integrated. A risk that was not asked for is zero.

        References:
            [EQ-MEAS-CONF-070], [EQ-MEAS-CONF-061].

        """
        k = self.size
        lower = cholesky(acceptance.matrix)
        inv_lt = transpose(_inverse_lower(lower))
        radius = math.sqrt(acceptance.level)
        scale = radius**k / math.prod(lower[i][i] for i in range(k))
        sphere = _sphere_rule(k, angular_order, 2 * angular_order)
        centre = tuple(acceptance.center)
        offset = tuple(
            a + b - c
            for a, b, c in zip(
                matvec(self.gain, centre),
                self.shift,
                self.tolerance.center,
                strict=True,
            )
        )
        shape = self.tolerance.matrix
        level = self.tolerance.level
        sv = matvec(shape, offset)
        c2 = math.fsum(x * y for x, y in zip(offset, sv, strict=True)) - level
        rays: list[tuple[Vec, float, list[float]]] = []
        for w_vec, w_ang in sphere:
            direction = matvec(inv_lt, w_vec)
            gd = tuple(radius * x for x in matvec(self.gain, direction))
            sg = matvec(shape, gd)
            a2 = math.fsum(x * y for x, y in zip(gd, sg, strict=True))
            b2 = math.fsum(x * y for x, y in zip(gd, sv, strict=True))
            roots: list[float] = []
            if a2 > 0.0:
                disc = b2 * b2 - a2 * c2
                if disc >= 0.0:
                    root = math.sqrt(disc)
                    roots = [(-b2 - root) / a2, (-b2 + root) / a2]
            rays.append((direction, w_ang, roots))
        count = len(rays)
        totals = [0.0, 0.0]
        radial = [0.0, 0.0]
        series = [0.0, 0.0]
        even = [0.0, 0.0]
        complete = [True, True]
        evaluations = 0
        for slot, wanted in ((0, consumer), (1, producer)):
            if not wanted:
                continue
            sample_radii = (0.25, 0.5, 0.75, 1.0) if slot == 0 else (1.0, 1.5, 2.5)
            proxies = [
                self.ray_proxy(centre, radius, direction, w_ang, sample_radii)
                for direction, w_ang, _ in rays
            ]
            order = sorted(range(count), key=lambda n: -proxies[n])
            done: dict[int, tuple[float, float, float]] = {}
            running = 0.0
            for node in order:
                direction, w_ang, roots = rays[node]
                samples: list[tuple[float, float]] = []

                def integrand(
                    r: float,
                    slot: int = slot,
                    samples: list[tuple[float, float]] = samples,
                    direction: Vec = direction,
                    w_ang: float = w_ang,
                ) -> float:
                    """Return the radial integrand on this ray.

                    References:
                        [EQ-MEAS-CONF-070].

                    """
                    y = tuple(
                        c + radius * r * d
                        for c, d in zip(centre, direction, strict=True)
                    )
                    weight = scale * w_ang * r ** (k - 1) * self.density(y)
                    if weight == 0.0:
                        return 0.0
                    if slot == 0:
                        p, bound, _ = self.kernel.complement(y)
                    else:
                        p, bound, _ = self.kernel.probability(y, True)
                    samples.append((weight * p, weight * bound))
                    return weight * p

                if slot == 0:
                    edges = [0.0, *[x for x in roots if 0.0 < x < 1.0], 1.0]
                else:
                    edges = [1.0, *[x for x in roots if x > 1.0], math.inf]
                floor = _FLOOR_FRACTION * radial_tolerance * running / count
                ray = 0.0
                ray_error = 0.0
                for a, b in zip(edges[:-1], edges[1:], strict=True):
                    piece = integrate(
                        integrand, a, b, abs_tol=floor, rel_tol=radial_tolerance
                    )
                    if not piece.converged and piece.nonzero_samples > 0:
                        piece = integrate(
                            integrand,
                            a,
                            b,
                            abs_tol=max(floor, 1e-13 * max(ray, 1e-300)),
                            rel_tol=radial_tolerance,
                        )
                    ray += piece.value
                    ray_error += piece.error_estimate
                    if not piece.converged and piece.nonzero_samples > 0:
                        ray_error = math.inf
                evaluations += len(samples)
                peak = max((g for g, _ in samples), default=0.0)
                relative = max(
                    (b / g for g, b in samples if g > 1e-8 * peak and g > 0.0),
                    default=0.0,
                )
                done[node] = (ray, ray_error, relative * ray)
                running += ray
                if max_evaluations is not None and evaluations > max_evaluations:
                    complete[slot] = False
                    break
            for node in sorted(done):
                ray, ray_error, series_term = done[node]
                totals[slot] += ray
                radial[slot] += ray_error
                series[slot] += series_term
                if k >= 2 and (node % (2 * angular_order)) % 2 == 0:
                    even[slot] += 2.0 * ray
        # the periodic rule with every other node of the last angle (same
        # rays, doubled weights) is a coarser rule of the same kind
        angular = (
            (abs(even[0] - totals[0]), abs(even[1] - totals[1]))
            if k >= 2
            else (0.0, 0.0)
        )
        return _DirectRisks(
            totals[0],
            totals[1],
            radial[0],
            radial[1],
            series[0],
            series[1],
            evaluations,
            angular[0],
            angular[1],
            complete[0],
            complete[1],
        )


@_equation("EQ-MEAS-CONF-070")
def _inverse_lower(lower: Mat) -> Mat:
    """Return the inverse of a lower triangular matrix with positive diagonal.

    Args:
        lower: Lower triangular ``k`` by ``k`` matrix.

    Returns:
        ``L^-1`` by forward substitution on the columns of the identity.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation of the registry is
        evaluated beyond the triangular solve.

    """
    k = len(lower)
    cols: list[list[float]] = []
    for c in range(k):
        x = [0.0] * k
        for i in range(k):
            rhs = (1.0 if i == c else 0.0) - math.fsum(
                lower[i][j] * x[j] for j in range(i)
            )
            x[i] = rhs / lower[i][i]
        cols.append(x)
    return tuple(tuple(cols[c][i] for c in range(k)) for i in range(k))


@_equation("EQ-MEAS-CONF-060")
@_equation("EQ-MEAS-CONF-070")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "Uses the published risk events, generalized from scalar intervals to "
        "ellipsoids."
    ),
)
@_scientific_method(
    "uncertis.ellipsoid_global_risks", operation="engineering.conformity.global_risks"
)
def ellipsoid_global_risks(
    tolerance: Ellipsoid,
    acceptance: Ellipsoid,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    *,
    radial_order: int = 16,
    angular_order: int = 10,
    series_tolerance: float = 1e-13,
    max_terms: int = 4000,
    estimate_error: bool = False,
    max_evaluations: int = _MAX_EVALUATIONS,
) -> EllipsoidGlobalRisks:
    """Return the global consumer's and producer's risks of an ellipsoid rule.

    ``P(accept)`` and ``P(conform)`` are the ellipsoid probabilities of
    [EQ-MEAS-CONF-060]. The consumer's risk ``int_A f_y(y) (1 - P(q in T | y))
    dy`` and the producer's ``int_{R^k minus A} f_y(y) P(q in T | y) dy`` are
    integrated over their own regions by the polar rule with adaptive radial
    integration described in the module documentation, so each keeps a
    relative accuracy however small it is [EQ-MEAS-CONF-070]. That route is
    taken only when the plain rule (``int_A f_y p`` with ``radial_order``
    fixed nodes, subtracted from ``P(accept)``) does not resolve the smaller
    risk: the plain rule is kept, with its values unchanged, when
    ``radial_order`` is below 16 or when its integral changes by at most
    ``1e-9`` of the smaller risk if the radial nodes are cut by an eighth.
    The result then has ``radial_error_estimate = nan``. Otherwise only the
    smaller risk is integrated directly (the producer's when ``P(accept) >=
    P(conform)``, the consumer's otherwise) and the larger one is the smaller
    plus ``|P(accept) - P(conform)|`` when the truncation bounds and the
    rounding of the two probabilities are at most a tenth of the target
    below times the larger risk; if they are not, the larger risk is
    integrated directly too. ``converged`` is
    true only when, for each risk, the radial error estimate plus the series
    truncation estimate (plus, for a larger risk obtained from the gap, the
    error bounds of the two probabilities) is below ``max(1e-8, 10 tol)``
    times that risk (``tol`` the radial tolerance of ``radial_order``), every
    radial integral converged and the exact probabilities settled; a mixture
    that reaches ``max_terms`` (a measurement error small against the region)
    leaves it false. The error of the angular rule is not part of
    ``converged``; it is reported in ``error_estimate`` (which is dominated
    by the bounds of the two probabilities when the larger risk is of
    ordinary size and the smaller one is negligible) and the angular
    difference of each risk is the quantity that a caller with an elongated
    region or a risk in the far tail should read and answer by raising
    ``angular_order``: a risk that is far in the tail is carried by few
    directions and the angular rule may need many more nodes than the
    default. No risk is ever returned negative: a plain value below zero
    (possible only for ``radial_order`` below 16, where it is kept without a
    check) is returned as zero with ``converged`` false.
    The result carries ``cubature_check`` as an indicator of the cubature
    error.

    Args:
        tolerance: Tolerance ellipsoid ``T`` of the true value.
        acceptance: Acceptance ellipsoid ``A`` of the reading.
        prior_mean: Mean ``mu`` of the true values (the process).
        prior_covariance: Covariance ``Sigma_q`` of the true values.
        error_covariance: Covariance ``Sigma_e`` of the reading error.
        radial_order: Gauss-Legendre nodes in the radius of the density
            check ``cubature_check``; the radial integrals of the risks are
            adaptive and take from it the relative tolerance
            ``max(1e-12, 10^(-(order + 2)/2))`` (``1e-9`` at the default).
        angular_order: Gauss-Legendre nodes in each colatitude; the periodic
            angle uses twice as many.
        series_tolerance: Relative truncation tolerance of the mixtures.
        max_terms: Largest number of mixture terms.
        estimate_error: If true, also repeat the angular rule with three
            quarters of the nodes per axis and use its difference to the two
            risks in ``error_estimate`` when larger than the free estimate
            (costs about as much again).
        max_evaluations: Largest number of evaluations of the conformance
            probability that the direct integrals of the two risks may use
            (the smaller risk first, then the larger one when it is also
            integrated). When an integral needs more it stops after the ray
            in hand with ``converged`` false, and the value of that risk is
            the larger of the sum over the rays done (the rays of largest
            mass first, a lower bound of the integral) and the plain value
            when that is positive and its change under the coarser radial
            rule is below it; the larger risk is then the smaller plus the
            gap. The integral of a risk far in the tail of an elongated
            region can take many evaluations.

    Returns:
        The risks, the probabilities they are built from and the numerical
        indicators.

    Raises:
        ValueError: If the dimensions differ, a covariance is not symmetric
            positive definite or an order is below 2.

    References:
        [EQ-MEAS-CONF-070], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

    """
    integer_at_least(max_evaluations, "max_evaluations")
    _check_orders(radial_order, angular_order)
    if acceptance.dimension != tolerance.dimension:
        raise ValueError("tolerance and acceptance must have one dimension")
    problem = _Problem(
        tolerance,
        prior_mean,
        prior_covariance,
        error_covariance,
        series_tolerance,
        max_terms,
    )
    p_acc = ellipsoid_probability(
        acceptance,
        problem.mean,
        problem.sy,
        tolerance=series_tolerance,
        max_terms=max_terms,
    )
    p_conf = ellipsoid_probability(
        tolerance,
        problem.mean,
        problem.sq,
        tolerance=series_tolerance,
        max_terms=max_terms,
    )
    total_f, plain_joint, bound_sum, plain_ok, plain_nodes = problem.integrate(
        acceptance, radial_order, angular_order
    )
    plain_consumer = p_acc.probability - plain_joint
    plain_producer = p_conf.probability - plain_joint
    plain_usable = plain_ok and p_acc.converged and p_conf.converged
    smallest = min(plain_consumer, plain_producer)
    changes: list[float] = []

    def plain_change() -> float:
        """Return the change of the plain integral under the coarser radial rule.

        References:
            [EQ-MEAS-CONF-070].

        """
        if not changes:
            coarse = _plain_check_order(radial_order)
            check = problem.integrate(acceptance, coarse, angular_order)[1]
            changes.append(abs(check - plain_joint))
        return changes[0]

    if plain_usable and _plain_suffices(
        problem, acceptance, plain_joint, smallest, radial_order, angular_order
    ):
        consumer_plain = max(0.0, plain_consumer)
        return EllipsoidGlobalRisks(
            consumer_plain,
            max(0.0, plain_producer),
            p_acc.probability,
            p_conf.probability,
            plain_joint,
            consumer_plain / p_acc.probability if p_acc.probability > 0.0 else math.nan,
            abs(total_f - p_acc.probability),
            (
                abs(
                    problem.integrate(
                        acceptance,
                        math.ceil(0.75 * radial_order),
                        math.ceil(0.75 * angular_order),
                    )[1]
                    - plain_joint
                )
                if estimate_error
                else math.nan
            ),
            bound_sum + p_acc.error_bound + p_conf.error_bound,
            plain_nodes,
            smallest >= 0.0,
        )
    tolerance_r = _radial_tolerance(radial_order)
    target = max(_RISK_TARGET, 10.0 * tolerance_r)
    # consumer - producer = P(accept) - P(conform) exactly, so the sign of the
    # gap says which risk is the smaller one: that one is integrated, and the
    # larger one is the smaller one plus the absolute gap, a sum of
    # non-negative numbers, whenever the two probabilities are exact enough
    gap = p_acc.probability - p_conf.probability
    small_producer = gap >= 0.0
    first = problem.risks(
        acceptance,
        angular_order,
        tolerance_r,
        consumer=not small_producer,
        producer=small_producer,
        max_evaluations=max_evaluations,
    )
    small, small_radial, small_series, small_angular, small_complete = _slot_of(
        first, small_producer
    )
    small_direct = small
    if not small_complete:
        # the sum over the rays done is a lower bound of the integral; the plain
        # value is preferred when it is positive, larger and its change under
        # the coarser radial rule is below it
        plain_small = plain_producer if small_producer else plain_consumer
        if plain_usable and plain_small > small and plain_change() < plain_small:
            small = plain_small
    identity_error = (
        p_acc.error_bound
        + p_conf.error_bound
        + _EPSILON * (p_acc.probability + p_conf.probability)
    )
    large = small + abs(gap)
    by_identity = small_complete and identity_error <= (
        _IDENTITY_FRACTION * target * large
    )
    second: _DirectRisks | None = None
    evaluations = first.evaluations
    if small_complete and not by_identity:
        remaining = None if max_evaluations is None else max_evaluations - evaluations
        if remaining is None or remaining > 0:
            second = problem.risks(
                acceptance,
                angular_order,
                tolerance_r,
                consumer=small_producer,
                producer=not small_producer,
                max_evaluations=remaining,
            )
            evaluations += second.evaluations
    large_direct = second is not None and _slot_of(second, not small_producer)[4]
    large_settled = by_identity or large_direct
    large_radial = large_series = large_angular = 0.0
    if second is not None and large_direct:
        large, large_radial, large_series, large_angular, _ = _slot_of(
            second, not small_producer
        )
    consumer, producer = (large, small) if small_producer else (small, large)
    consumer, producer = max(0.0, consumer), max(0.0, producer)
    # P(accept and conform) from the probability whose risk is the smaller
    # subtrahend, so that it keeps its significant digits
    if consumer <= producer:
        joint = p_acc.probability - consumer
    else:
        joint = p_conf.probability - producer
    angular = small_angular + large_angular
    if estimate_error:
        coarse = problem.risks(
            acceptance,
            math.ceil(0.75 * angular_order),
            tolerance_r,
            consumer=not small_producer or large_direct,
            producer=small_producer or large_direct,
            max_evaluations=max_evaluations,
        )
        done_small = _slot_of(coarse, small_producer)
        spread = abs(done_small[0] - small_direct)
        complete_all = done_small[4]
        if large_direct:
            done_large = _slot_of(coarse, not small_producer)
            spread += abs(done_large[0] - large)
            complete_all = complete_all and done_large[4]
        if complete_all:
            angular = max(angular, spread)
    large_error = (
        large_radial + large_series
        if large_direct
        else small_radial + small_series + identity_error
    )
    err = (
        angular
        + small_radial
        + small_series
        + large_radial
        + large_series
        + (0.0 if large_direct else identity_error)
    )
    settled = all(
        error <= target * risk
        for error, risk in (
            (small_radial + small_series, small),
            (large_error, large),
        )
        if risk > 0.0
    )
    settled = settled and small_complete and large_settled
    series = small_series + large_series
    return EllipsoidGlobalRisks(
        consumer,
        producer,
        p_acc.probability,
        p_conf.probability,
        joint,
        consumer / p_acc.probability if p_acc.probability > 0.0 else math.nan,
        abs(
            problem.density_mass(acceptance, radial_order, angular_order)
            - p_acc.probability
        ),
        err,
        series,
        evaluations,
        settled and p_acc.converged and p_conf.converged,
        small_radial + large_radial,
    )


@dataclass(frozen=True)
class EllipsoidGuardBand:
    """The acceptance ellipsoid that meets a target consumer's risk.

    Args:
        scale: Factor ``g`` applied to the semi-axes of the base ellipsoid
            (below 1 for a guard band inside it).
        acceptance: The scaled acceptance ellipsoid.
        risks: The global risks of that region.
        target: The target consumer's risk.
        evaluations: Number of evaluations of the global risks.

    References:
        [EQ-MEAS-CONF-071].

    """

    scale: float
    acceptance: Ellipsoid
    risks: EllipsoidGlobalRisks
    target: float
    evaluations: int


@_equation("EQ-MEAS-CONF-070")
@_equation("EQ-MEAS-CONF-071")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 8.3.2 and 9.5.4",
    review="locator_checked",
    relation="background",
    note=(
        "The source supports narrowing acceptance to control risk; the "
        "ellipsoid scaling rule is local."
    ),
)
@_scientific_method(
    "uncertis.ellipsoid_guard_band", operation="engineering.conformity.guard_band"
)
def ellipsoid_guard_band(
    tolerance: Ellipsoid,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    target_consumer_risk: float,
    *,
    base_acceptance: Ellipsoid | None = None,
    radial_order: int = 16,
    angular_order: int = 10,
    series_tolerance: float = 1e-13,
    max_terms: int = 4000,
    scale_tolerance: float = 1e-10,
) -> EllipsoidGuardBand:
    """Return the scale of the acceptance ellipsoid with a given consumer's risk.

    The acceptance region is ``A(g)``, the base ellipsoid with its semi-axes
    multiplied by ``g`` (the tolerance ellipsoid itself by default). The
    global consumer's risk ``R_C(g)`` increases strictly with ``g`` from 0 to
    ``1 - P(conform)``, so the scale with ``R_C(g)`` equal to the target is
    found by bracketing and Brent's method [EQ-MEAS-CONF-071]. A target
    below the risk at ``g = 1`` gives a guard band (``g < 1``).

    Args:
        tolerance: Tolerance ellipsoid ``T``.
        prior_mean: Mean of the true values.
        prior_covariance: Covariance of the true values.
        error_covariance: Covariance of the reading error.
        target_consumer_risk: Target global consumer's risk in
            ``(0, 1 - P(conform))``.
        base_acceptance: Shape and centre of the acceptance region; defaults
            to ``tolerance``.
        radial_order: Radial nodes of the cubature.
        angular_order: Colatitude nodes of the cubature.
        series_tolerance: Relative truncation tolerance of the mixtures.
        max_terms: Largest number of mixture terms.
        scale_tolerance: Absolute tolerance of the scale.

    Returns:
        The scale, the region, its global risks and the evaluation count.

    Raises:
        ValueError: If the target is not attainable, an input is invalid or
            no bracket is found.

    References:
        [EQ-MEAS-CONF-071], [EQ-MEAS-CONF-070], [REF-JCGM-106-2012, Sections 8.3.2 and
        9.5.4].

    """
    target = float(target_consumer_risk)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("target_consumer_risk must be positive and finite")
    base = tolerance if base_acceptance is None else base_acceptance
    if base.dimension != tolerance.dimension:
        raise ValueError("tolerance and base_acceptance must have one dimension")
    _check_orders(radial_order, angular_order)
    problem = _Problem(
        tolerance,
        prior_mean,
        prior_covariance,
        error_covariance,
        series_tolerance,
        max_terms,
    )
    p_conf = ellipsoid_probability(
        tolerance, problem.mean, problem.sq, tolerance=series_tolerance
    ).probability
    if target >= 1.0 - p_conf:
        raise ValueError(
            "target_consumer_risk must be below the risk 1 - P(conform) of "
            "accepting everything"
        )
    count = 0

    def consumer(g: float) -> float:
        """Return the global consumer's risk at the scale ``g``.

        References:
            [EQ-MEAS-CONF-070].

        """
        nonlocal count
        count += 1
        region = scale_ellipsoid(base, g)
        p_acc = ellipsoid_probability(
            region,
            problem.mean,
            problem.sy,
            tolerance=series_tolerance,
            max_terms=max_terms,
        )
        _, joint, _, ok, _ = problem.integrate(region, radial_order, angular_order)
        plain = p_acc.probability - joint
        if (
            ok
            and p_acc.converged
            and _plain_suffices(
                problem, region, joint, plain, radial_order, angular_order
            )
        ):
            return plain
        direct = problem.risks(
            region,
            angular_order,
            _radial_tolerance(radial_order),
            producer=False,
            max_evaluations=_MAX_EVALUATIONS,
        )
        return direct.consumer if direct.consumer_complete else plain

    lo, hi = 1.0, 1.0
    if consumer(1.0) > target:
        for _ in range(80):
            lo *= 0.5
            if consumer(lo) <= target:
                break
        else:
            raise ValueError("no scale below 1 meets the target")
    else:
        for _ in range(60):
            hi *= 2.0
            if consumer(hi) >= target:
                break
        else:
            raise ValueError("no scale above 1 meets the target")
        lo = hi / 2.0 if hi > 1.0 else lo
    root = brent_root(lambda g: consumer(g) - target, lo, hi, tolerance=scale_tolerance)
    region = scale_ellipsoid(base, root.root)
    risks = ellipsoid_global_risks(
        tolerance,
        region,
        prior_mean,
        prior_covariance,
        error_covariance,
        radial_order=radial_order,
        angular_order=angular_order,
        series_tolerance=series_tolerance,
        max_terms=max_terms,
        estimate_error=True,
    )
    return EllipsoidGuardBand(root.root, region, risks, target, count)
