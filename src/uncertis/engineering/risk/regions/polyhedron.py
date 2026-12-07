"""Conformity risks of a vector measurand with polyhedral regions.

A true value ``q ~ N(mu, Sigma_q)`` in ``R^k`` is read as ``y = q + e`` with
``e ~ N(0, Sigma_e)`` independent of ``q``. The item conforms when ``q`` lies in a
tolerance polyhedron ``T = {x : A_T x <= b_T}`` and is accepted when ``y`` lies in an
acceptance polyhedron ``A = {x : A_A x <= b_A}``, any number of linear inequalities in
any number of components (derived here). A box is the polyhedron with ``2k``
axis-parallel faces, and for it every result equals the rectangle probabilities of
:mod:`uncertis.engineering.risk.lot.correlated`; for ``k = 2`` the polyhedron is a
convex polygon and the results equal those of
:mod:`uncertis.engineering.risk.regions.bivariate`; for ``k >= 3`` neither module covers
a region with oblique faces.

*Probability of a polyhedron.* For ``X ~ N(m, S)`` with Cholesky factor
``S = C C'`` write ``X = m + C z`` with independent standard normal ``z``. Each
inequality ``a'x <= b`` becomes ``g'z <= h`` with ``g = C'a`` and
``h = b - a'm``; because ``C`` is lower triangular, ``g`` vanishes beyond the
last component ``p`` on which ``a`` is non-zero, so the inequality bounds
``z_p`` given ``z_1, ..., z_{p-1}``. The inequalities that end at component
``i`` give an interval for ``z_i`` given the earlier values, and
``P(X in T) = E[prod_i (Phi(hi_i) - Phi(lo_i))]`` when each ``z_i`` is drawn
from the standard normal law truncated to its interval, with the last level
exact [EQ-MEAS-CONF-080]. The expectation over the first ``k - 1`` levels is
evaluated by a randomly shifted Korobov lattice on the unit cube; the
integrand is continuous and piecewise smooth, and the standard error of the
shifted copies is reported. For ``k = 1`` the value is a difference of two
distribution functions and exact.

*Specific risks.* For a reading ``y`` the true value has the posterior
``N(K y + b, S)``; the specific consumer's risk of accepting is
``1 - P(q in T | y)`` and the specific producer's risk of rejecting is
``P(q in T | y)`` [EQ-MEAS-CONF-081].

*Global risks.* ``P(accept)`` and ``P(conform)`` are polyhedron probabilities of
``y`` and ``q``; ``P(accept and conform)`` is the probability of the
polyhedron ``{(y, q) : A_A y <= b_A, A_T q <= b_T}`` of the ``2k`` vector
``(y, q)`` with covariance ``[[Sigma_q + Sigma_e, Sigma_q], [Sigma_q,
Sigma_q]]``, and the risks are differences [EQ-MEAS-CONF-082].

References:
    [EQ-MEAS-CONF-080], [EQ-MEAS-CONF-081], [EQ-MEAS-CONF-082],
    [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis.core import require_finite_real
from uncertis.engineering.risk.conformity.scalar import _conformance_split
from uncertis.engineering.risk.lot.correlated import _KOROBOV, _PRIMES, _phi
from uncertis.engineering.risk.regions.ellipsoid import _posterior, _spd, _vector
from uncertis.numerics.linalg import cholesky, matvec, symmetrize

__all__ = [
    "Polyhedron",
    "PolyhedronGlobalRisks",
    "PolyhedronProbability",
    "PolyhedronSpecificRisk",
    "polyhedron_global_risks",
    "polyhedron_probability",
    "polyhedron_specific_risk",
]

_STANDARD = NormalDist()
_TINY = 1e-300
_TOP = 1.0 - 1e-16
_EPS = 2.0**-52

Vec = tuple[float, ...]
Mat = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Polyhedron:
    """A polyhedron ``{x : normals[i] . x <= offsets[i] for all i}``.

    Args:
        normals: One non-zero row of ``k`` finite numbers per inequality.
        offsets: One finite right-hand side per inequality.

    Raises:
        ValueError: If there is no inequality, a row has the wrong length, is
            zero or is not finite, or the number of offsets differs.

    References:
        [EQ-MEAS-CONF-080].

    """

    normals: tuple[Vec, ...]
    offsets: Vec

    def __post_init__(self) -> None:
        """Validate and store the inequalities as tuples.

        Raises:
            ValueError: If an inequality is invalid.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation is evaluated.

        """
        if not self.normals:
            raise ValueError("a polyhedron needs at least one inequality")
        rows = tuple(_vector(r, "normal") for r in self.normals)
        k = len(rows[0])
        if any(len(r) != k for r in rows):
            raise ValueError("every normal must have the same length")
        if any(all(v == 0.0 for v in r) for r in rows):
            raise ValueError("a normal must not be zero")
        if len(self.offsets) != len(rows):
            raise ValueError("one offset is needed per normal")
        offs = tuple(float(require_finite_real(b, name="offset")) for b in self.offsets)
        object.__setattr__(self, "normals", rows)
        object.__setattr__(self, "offsets", offs)

    @classmethod
    def box(cls, lower: Sequence[float], upper: Sequence[float]) -> Polyhedron:
        """Return the box ``prod [lower_i, upper_i]``.

        Args:
            lower: Lower limits (``-inf`` allowed).
            upper: Upper limits (``inf`` allowed), above ``lower``.

        Returns:
            The box as a polyhedron; an infinite limit adds no face.

        Raises:
            ValueError: If the lengths differ, a pair is reversed or not a
                number, or no limit is finite.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation is evaluated.

        """
        if len(lower) != len(upper) or not lower:
            raise ValueError("lower and upper must have one length")
        k = len(lower)
        rows: list[Vec] = []
        offs: list[float] = []
        for i, (lo, hi) in enumerate(zip(lower, upper, strict=True)):
            if math.isnan(lo) or math.isnan(hi) or not lo < hi:
                raise ValueError("each lower limit must be below its upper limit")
            unit = tuple(1.0 if j == i else 0.0 for j in range(k))
            if hi < math.inf:
                rows.append(unit)
                offs.append(hi)
            if lo > -math.inf:
                rows.append(tuple(-v for v in unit))
                offs.append(-lo)
        return cls(tuple(rows), tuple(offs))

    @property
    def dimension(self) -> int:
        """Return the number of components ``k``.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation is evaluated.

        """
        return len(self.normals[0])

    def contains(self, point: Sequence[float]) -> bool:
        """Return whether a point satisfies every inequality.

        Args:
            point: A point in ``R^k``.

        Returns:
            ``True`` when ``normals[i] . point <= offsets[i]`` for all ``i``.

        Raises:
            ValueError: If the point has the wrong length or is not finite.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation of the registry is
            evaluated beyond the inequalities.

        """
        x = _vector(point, "point", self.dimension)
        return all(
            math.fsum(a * v for a, v in zip(row, x, strict=True)) <= b
            for row, b in zip(self.normals, self.offsets, strict=True)
        )

    def scaled(self, factor: float, about: Sequence[float]) -> Polyhedron:
        """Return the polyhedron scaled by ``factor`` about a point.

        Args:
            factor: Positive scale; below one shrinks the polyhedron (a guard
                band), above one widens it.
            about: Centre of the scaling.

        Returns:
            ``{about + factor (x - about) : x in self}``, with offsets
            ``a . about + factor (b - a . about)``.

        Raises:
            ValueError: If the factor is not positive and finite or the centre
                has the wrong length.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation of the registry is
            evaluated beyond the affine map of the inequalities.

        """
        f = float(require_finite_real(factor, name="factor"))
        if f <= 0.0:
            raise ValueError("factor must be positive")
        c = _vector(about, "about", self.dimension)
        offs = []
        for row, b in zip(self.normals, self.offsets, strict=True):
            ac = math.fsum(a * v for a, v in zip(row, c, strict=True))
            offs.append(ac + f * (b - ac))
        return Polyhedron(self.normals, tuple(offs))


@dataclass(frozen=True)
class PolyhedronProbability:
    """The probability of a polyhedron under a normal law.

    Args:
        value: ``P(X in P)``.
        error_estimate: Standard error of the shifted lattice copies (zero
            when the value is exact, ``nan`` for a single copy).
        method: ``"closed form"`` or ``"lattice"``.
        evaluations: Number of integrand evaluations.
        dimension: Number of components.

    References:
        [EQ-MEAS-CONF-080].

    """

    value: float
    error_estimate: float
    method: str
    evaluations: int
    dimension: int


class _Kernel:
    """The separation-of-variables integrand of a polyhedron under a normal law.

    Args:
        mean: Mean of the vector.
        covariance: Symmetric positive definite covariance.
        rows: Inequality normals in the coordinates of the vector.
        offsets: Right-hand sides.

    References:
        [EQ-MEAS-CONF-080].

    """

    def __init__(
        self,
        mean: Vec,
        covariance: Mat,
        rows: Sequence[Vec],
        offsets: Sequence[float],
    ) -> None:
        """Group the inequalities by the last component they involve.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation of the registry is
            evaluated beyond the transformed inequalities ``g'z <= h``.

        """
        d = len(mean)
        low = cholesky(covariance)
        self.dimension = d
        self.levels: list[list[tuple[Vec, float]]] = [[] for _ in range(d)]
        for a, b in zip(rows, offsets, strict=True):
            last = max(j for j in range(d) if a[j] != 0.0)
            g = tuple(
                math.fsum(low[i][j] * a[i] for i in range(j, last + 1))
                for j in range(last + 1)
            )
            h = b - math.fsum(a[i] * mean[i] for i in range(d))
            self.levels[last].append((g, h))

    def value(self, w: Sequence[float]) -> float:
        """Return the integrand at a point of the unit cube.

        Args:
            w: ``d - 1`` numbers in ``(0, 1)``.

        Returns:
            The product of the conditional masses along the truncated
            sampling path (exact in the last level) [EQ-MEAS-CONF-080].

        References:
            [EQ-MEAS-CONF-080].

        """
        d = self.dimension
        z = [0.0] * d
        prod = 1.0
        inv = _STANDARD.inv_cdf
        for i in range(d):
            lo, hi = -math.inf, math.inf
            for g, h in self.levels[i]:
                s = 0.0
                for j in range(i):
                    s += g[j] * z[j]
                c = g[i]
                r = (h - s) / c
                if c > 0.0:
                    hi = min(hi, r)
                else:
                    lo = max(lo, r)
            if not hi > lo:
                return 0.0
            flip = lo > 0.0
            if flip:
                e, f = _phi(-hi), _phi(-lo)
            else:
                e, f = _phi(lo), _phi(hi)
            diff = f - e
            if diff <= 0.0:
                return 0.0
            prod *= diff
            if i < d - 1:
                p = min(max(e + w[i] * diff, _TINY), _TOP)
                z[i] = -inv(p) if flip else inv(p)
        return prod


def _lattice(
    integrand: Callable[[Sequence[float]], float],
    dims: int,
    points: int,
    copies: int,
) -> tuple[float, float]:
    """Return the mean of an integrand over the cube by a shifted Korobov lattice.

    Args:
        integrand: Function of ``dims`` numbers in ``(0, 1)``.
        dims: Number of levels, at least one.
        points: Lattice points per copy (a size with a stored generator).
        copies: Number of shifted copies, at least two.

    Returns:
        The mean over the copies of the sample mean of the integrand on the
        tent-transformed lattice ``frac(i a^j / N + s_j)`` and the standard
        error of the copies [EQ-MEAS-CONF-080].

    References:
        [EQ-MEAS-CONF-080].

    """
    table = _KOROBOV[points]
    a = table[min(dims, len(table)) - 1]
    gen = [pow(a, j, points) / points for j in range(dims)]
    base = [math.sqrt(_PRIMES[j % len(_PRIMES)] + 0.5) % 1.0 for j in range(dims)]
    means: list[float] = []
    for c in range(copies):
        shifts = [((c + 1) * base[j]) % 1.0 for j in range(dims)]
        acc = 0.0
        for n in range(points):
            w = [
                1.0 - abs(2.0 * ((n * gen[j] + shifts[j]) % 1.0) - 1.0)
                for j in range(dims)
            ]
            acc += integrand(w)
        means.append(acc / points)
    mean = sum(means) / copies
    var = sum((m - mean) ** 2 for m in means) / (copies - 1)
    return mean, math.sqrt(var / copies)


def _check_rule(points: int, copies: int) -> None:
    """Validate the lattice parameters.

    Args:
        points: Points per copy.
        copies: Number of copies.

    Raises:
        ValueError: If ``points`` has no stored generator or ``copies < 2``.

    References:
        [EQ-MEAS-CONF-080]. No mathematical equation is evaluated.

    """
    if points not in _KOROBOV:
        raise ValueError(f"lattice_points must be one of {sorted(_KOROBOV)}")
    if copies < 2:
        raise ValueError("lattice_copies must be at least 2")


def _probability(
    mean: Vec,
    covariance: Mat,
    rows: Sequence[Vec],
    offsets: Sequence[float],
    points: int,
    copies: int,
) -> PolyhedronProbability:
    """Return the probability that a normal vector satisfies the inequalities.

    Args:
        mean: Mean vector.
        covariance: Symmetric positive definite covariance.
        rows: Inequality normals.
        offsets: Right-hand sides.
        points: Lattice points per copy.
        copies: Number of shifted copies.

    Returns:
        The probability with its error estimate [EQ-MEAS-CONF-080].

    References:
        [EQ-MEAS-CONF-080].

    """
    kernel = _Kernel(mean, covariance, rows, offsets)
    d = kernel.dimension
    if d == 1:
        return PolyhedronProbability(kernel.value(()), 0.0, "closed form", 1, 1)
    value, error = _lattice(kernel.value, d - 1, points, copies)
    return PolyhedronProbability(
        min(max(value, 0.0), 1.0), error, "lattice", points * copies, d
    )


def polyhedron_probability(
    region: Polyhedron,
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> PolyhedronProbability:
    """Return ``P(X in region)`` for ``X ~ N(mean, covariance)``.

    With ``X = m + C z`` the inequalities become ``g'z <= h``, those ending at
    component ``i`` bound ``z_i`` given the earlier values, and the
    probability is the expectation of the product of the conditional masses
    when each ``z_i`` is drawn from the standard normal law truncated to its
    interval, the last level exact [EQ-MEAS-CONF-080]. The expectation over
    the first ``k - 1`` levels is a shifted Korobov lattice; its standard
    error is the spread of the copies and is not a bound.

    Args:
        region: The polyhedron.
        mean: Mean vector in ``R^k``.
        covariance: Symmetric positive definite ``k`` by ``k`` covariance.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.

    Returns:
        The probability, its standard error and the rule used.

    Raises:
        ValueError: If the sizes disagree, the covariance is not positive
            definite or a rule parameter is out of range.

    References:
        [EQ-MEAS-CONF-080].

    """
    _check_rule(lattice_points, lattice_copies)
    k = region.dimension
    m = _vector(mean, "mean", k)
    s = _spd(covariance, "covariance", k)
    return _probability(
        m, s, region.normals, region.offsets, lattice_points, lattice_copies
    )


@dataclass(frozen=True)
class PolyhedronSpecificRisk:
    """The specific conformance probability and risks of a reading.

    Args:
        posterior_mean: Mean of the true value given the reading.
        posterior_covariance: Covariance of the true value given the reading.
        conformance_probability: ``P(q in T | y)``.
        consumer_risk: ``1 - P(q in T | y)`` (risk of accepting).
        producer_risk: ``P(q in T | y)`` (risk of rejecting).
        accepted: Whether the reading lies in the acceptance polyhedron, or
            ``None`` when none was given.
        error_estimate: Standard error of the conformance probability.
        risk_resolution: Absolute error that ``consumer_risk`` may carry. A
            box under an uncorrelated posterior is evaluated as the
            complement of a product of side probabilities, with a relative
            accuracy of a few units of rounding down to the smallest
            representable risk. For any other polyhedron the risk is
            ``1 - P`` of a lattice estimate and the resolution is the larger
            of the rounding of ``1`` and three standard errors; a
            ``consumer_risk`` not above it is not resolved.

    References:
        [EQ-MEAS-CONF-081].

    """

    posterior_mean: Vec
    posterior_covariance: Mat
    conformance_probability: float
    consumer_risk: float
    producer_risk: float
    accepted: bool | None
    error_estimate: float
    risk_resolution: float = 0.0


def _box_split(
    rows: Sequence[Vec], offsets: Sequence[float], mean: Vec, covariance: Mat
) -> tuple[float, float] | None:
    """Return ``(P(inside), P(outside))`` of a box under an uncorrelated law.

    Every inequality ``a x_j <= b`` bounds one coordinate; the probability is
    the product of the side probabilities and the probability of the
    complement is ``1 - prod(1 - q_j)`` with the side complements ``q_j``
    from tail probabilities, evaluated as ``-expm1(sum(log1p(-q_j)))``
    [EQ-MEAS-CONF-081].

    Args:
        rows: Inequality normals.
        offsets: Right-hand sides.
        mean: Mean of the normal vector.
        covariance: Symmetric positive definite covariance.

    Returns:
        ``(inside, outside)``, or ``None`` when an inequality involves more
        than one coordinate or the covariance is not diagonal.

    References:
        [EQ-MEAS-CONF-081].

    """
    size = len(mean)
    if any(covariance[i][j] != 0.0 for i in range(size) for j in range(size) if i != j):
        return None
    lows = [-math.inf] * size
    highs = [math.inf] * size
    for a, b in zip(rows, offsets, strict=True):
        axes = [j for j in range(size) if a[j] != 0.0]
        if len(axes) != 1:
            return None
        j = axes[0]
        bound = b / a[j]
        if a[j] > 0.0:
            highs[j] = min(highs[j], bound)
        else:
            lows[j] = max(lows[j], bound)
    inside = 1.0
    log_keep = 0.0
    full = False
    for j in range(size):
        if lows[j] == -math.inf and highs[j] == math.inf:
            continue
        if lows[j] > highs[j]:
            return 0.0, 1.0
        side_in, side_out = _conformance_split(
            mean[j], math.sqrt(covariance[j][j]), lows[j], highs[j]
        )
        inside *= side_in
        if side_out >= 1.0:
            full = True
        else:
            log_keep += math.log1p(-side_out)
    return inside, (1.0 if full else -math.expm1(log_keep))


def polyhedron_specific_risk(
    reading: Sequence[float],
    tolerance_region: Polyhedron,
    error_covariance: Sequence[Sequence[float]],
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    acceptance: Polyhedron | None = None,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> PolyhedronSpecificRisk:
    """Return the specific conformance probability and risks of a reading.

    The posterior of the true value is ``N(K y + b, S)``, ``N(y, Sigma_e)``
    without a prior; the specific consumer's risk is ``1 - P(q in T | y)`` and
    the producer's is ``P(q in T | y)`` [EQ-MEAS-CONF-081]. A box under an
    uncorrelated posterior has the closed form of a product of side
    probabilities and its risk keeps its relative accuracy far into the tail;
    for any other polyhedron the risk is ``1 - P`` of a lattice estimate, and
    ``risk_resolution`` gives the absolute size below which it is not
    resolved.

    Args:
        reading: The reading ``y`` in ``R^k``.
        tolerance_region: Tolerance polyhedron ``T``.
        error_covariance: Covariance of the reading error.
        prior_mean: Prior mean of the true value, or ``None`` for a flat prior.
        prior_covariance: Prior covariance, or ``None`` for a flat prior.
        acceptance: Optional acceptance polyhedron, only to set ``accepted``.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.

    Returns:
        The posterior, the conformance probability and the two risks.

    Raises:
        ValueError: If an input is invalid or exactly one of the prior mean
            and covariance is given.

    References:
        [EQ-MEAS-CONF-081], [REF-JCGM-106-2012, Section 9.5].

    """
    _check_rule(lattice_points, lattice_copies)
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
    s = symmetrize(s, name="posterior_covariance")
    accepted = None if acceptance is None else acceptance.contains(y)
    box = _box_split(tolerance_region.normals, tolerance_region.offsets, m, s)
    if box is not None:
        return PolyhedronSpecificRisk(
            m, s, box[0], box[1], box[0], accepted, 0.0, 4.0 * _EPS * box[1]
        )
    p = _probability(
        m,
        s,
        tolerance_region.normals,
        tolerance_region.offsets,
        lattice_points,
        lattice_copies,
    )
    return PolyhedronSpecificRisk(
        m,
        s,
        p.value,
        1.0 - p.value,
        p.value,
        accepted,
        p.error_estimate,
        max(_EPS, 3.0 * p.error_estimate),
    )


@dataclass(frozen=True)
class PolyhedronGlobalRisks:
    """Global consumer's and producer's risks of a polyhedral acceptance region.

    Args:
        consumer_risk: ``P(accept and not conform)``.
        producer_risk: ``P(reject and conform)``.
        probability_accept: ``P(y in A)``.
        probability_conform: ``P(q in T)``.
        accept_and_conform: ``P(y in A and q in T)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the item is never accepted).
        error_consumer: Standard error of ``consumer_risk`` (the two
            standard errors of its terms added in quadrature).
        error_producer: Standard error of ``producer_risk`` in the same way.
        error_joint: Standard error of ``accept_and_conform``.

    References:
        [EQ-MEAS-CONF-082].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_conform: float
    accept_and_conform: float
    conditional_consumer_risk: float
    error_consumer: float
    error_producer: float
    error_joint: float


def polyhedron_global_risks(
    tolerance: Polyhedron,
    acceptance: Polyhedron,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    *,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> PolyhedronGlobalRisks:
    """Return the global risks of accepting when the reading is in a polyhedron.

    ``P(accept)`` and ``P(conform)`` are polyhedron probabilities of
    ``N(mu, Sigma_q + Sigma_e)`` and ``N(mu, Sigma_q)``; ``P(accept and
    conform)`` is the probability of the polyhedron
    ``{(y, q) : A_A y <= b_A, A_T q <= b_T}`` under the law of ``(y, q)`` with
    mean ``(mu, mu)`` and covariance ``[[Sigma_q + Sigma_e, Sigma_q],
    [Sigma_q, Sigma_q]]`` [EQ-MEAS-CONF-082]. The consumer's risk is
    ``P(accept) - P(accept and conform)`` and the producer's is
    ``P(conform) - P(accept and conform)``.

    Args:
        tolerance: Tolerance polyhedron ``T``.
        acceptance: Acceptance polyhedron ``A`` of the same dimension.
        prior_mean: Mean of the true values (the process).
        prior_covariance: Covariance of the true values.
        error_covariance: Covariance of the reading error.
        lattice_points: Lattice points per copy, 4093 or 16381.
        lattice_copies: Number of shifted copies, at least 2.

    Returns:
        The risks, the underlying probabilities and standard errors.

    Raises:
        ValueError: If an input is invalid or the dimensions disagree.

    References:
        [EQ-MEAS-CONF-082], [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4].

    """
    _check_rule(lattice_points, lattice_copies)
    k = tolerance.dimension
    if acceptance.dimension != k:
        raise ValueError("tolerance and acceptance must have one dimension")
    mu = _vector(prior_mean, "prior_mean", k)
    sq = _spd(prior_covariance, "prior_covariance", k)
    se = _spd(error_covariance, "error_covariance", k)
    sy = tuple(tuple(sq[i][j] + se[i][j] for j in range(k)) for i in range(k))
    p_acc = _probability(
        mu, sy, acceptance.normals, acceptance.offsets, lattice_points, lattice_copies
    )
    p_conf = _probability(
        mu, sq, tolerance.normals, tolerance.offsets, lattice_points, lattice_copies
    )
    zeros = (0.0,) * k
    rows = tuple(a + zeros for a in acceptance.normals) + tuple(
        zeros + a for a in tolerance.normals
    )
    offsets = acceptance.offsets + tolerance.offsets
    cov = tuple(
        tuple(sy[i][j] for j in range(k)) + tuple(sq[i][j] for j in range(k))
        for i in range(k)
    ) + tuple(
        tuple(sq[i][j] for j in range(k)) + tuple(sq[i][j] for j in range(k))
        for i in range(k)
    )
    both = _probability(mu + mu, cov, rows, offsets, lattice_points, lattice_copies)
    consumer = p_acc.value - both.value
    producer = p_conf.value - both.value
    return PolyhedronGlobalRisks(
        consumer,
        producer,
        p_acc.value,
        p_conf.value,
        both.value,
        consumer / p_acc.value if p_acc.value > 0.0 else float("nan"),
        math.hypot(p_acc.error_estimate, both.error_estimate),
        math.hypot(p_conf.error_estimate, both.error_estimate),
        both.error_estimate,
    )
