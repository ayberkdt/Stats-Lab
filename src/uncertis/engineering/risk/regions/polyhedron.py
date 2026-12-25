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

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least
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

    @_equation("EQ-MEAS-CONF-080")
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
    @_equation("EQ-MEAS-CONF-080")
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
    @_equation("EQ-MEAS-CONF-080")
    def dimension(self) -> int:
        """Return the number of components ``k``.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation is evaluated.

        """
        return len(self.normals[0])

    @_equation("EQ-MEAS-CONF-080")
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

    @_equation("EQ-MEAS-CONF-080")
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

    @_equation("EQ-MEAS-CONF-080")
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

    @_equation("EQ-MEAS-CONF-080")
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


@_equation("EQ-MEAS-CONF-080")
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


@_equation("EQ-MEAS-CONF-080")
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
    integer_at_least(copies, "lattice_copies", 2)


@_equation("EQ-MEAS-CONF-080")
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


@_equation("EQ-MEAS-CONF-080")
@_scientific_method(
    "uncertis.polyhedron_probability", operation="engineering.conformity.region_mass"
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
        risk_resolution: Absolute error that ``consumer_risk`` may carry; a
            ``consumer_risk`` not above it is not resolved. A box under an
            uncorrelated posterior is the complement of a product of side
            probabilities, with a relative accuracy of a few units of
            rounding down to the smallest representable risk. For any other
            polyhedron the risk is either ``1 - P`` of a lattice estimate,
            with the larger of the rounding of ``1`` and three standard
            errors, or the sum of the probabilities of the disjoint pieces of
            the complement, one per face, with three standard errors carried
            through the outer integral, the quadrature error estimates and a
            few units of rounding of the value; the second is used when its
            resolution is the smaller. These are estimates, not bounds. In
            four or more dimensions the second is replaced by the sum of the
            normal tails of the faces, an upper bound of the risk, and the
            resolution is its distance from the largest of them, a lower
            bound.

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


@_equation("EQ-MEAS-CONF-081")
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


_SQRT2 = math.sqrt(2.0)
_SQRT_TWO_PI = math.sqrt(2.0 * math.pi)
# A face is treated as parallel to the face of its piece when the length of the
# component of its unit normal orthogonal to that face is at most this number.
_PARALLEL = 1e-12
# Gauss-Kronrod 7/15 rule on [-1, 1] (nodes, Kronrod weights, Gauss weights of
# the nodes with odd index and of the centre).
_GK_NODES = (
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144838258730,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
)
_GK_WEIGHTS = (
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
)
_GK_CENTRE = 0.209482141084727828012999174891714
_G_WEIGHTS = (
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
)
_G_CENTRE = 0.417959183673469387755102040816327
# Five-point Gauss-Legendre rule on [-1, 1] for narrow intervals.
_GL5 = (
    (0.0, 0.5688888888888889),
    (0.5384693101056831, 0.4786286704993665),
    (-0.5384693101056831, 0.4786286704993665),
    (0.9061798459386640, 0.2369268850561891),
    (-0.9061798459386640, 0.2369268850561891),
)
# Relative tolerance and largest number of panels of the outer integral over the
# face coordinate, for an inner factor in closed form (two dimensions) and for an
# inner factor that is itself a face-wise complement (three or more dimensions).
_OUTER_PLANE = (1e-12, 120)
_OUTER_SPACE = (1e-12, 48)
# The face-wise complement is tried when the resolution of ``1 - P`` exceeds
# this fraction of the risk; two dimensions are cheap, more are not.
_TAIL_TRIGGER_PLANE = 1e-9
_TAIL_TRIGGER_SPACE = 1e-2
# Largest dimension in which the face-wise complement is computed. Its cost
# grows by a factor of the number of faces times the nodes of one outer
# integral with every dimension: seconds in three dimensions, minutes in four.
_SPLIT_DIMENSION = 3

Face = tuple[Vec, float]


@_equation("EQ-MEAS-CONF-081")
def _normal_upper(x: float) -> float:
    """Return the standard normal upper tail ``Q(x) = 1 - Phi(x)``.

    Args:
        x: Argument, possibly infinite.

    Returns:
        ``Q(x)`` through the complementary error function, accurate in the
        tail.

    References:
        [EQ-MEAS-CONF-081]. No mathematical equation of the registry is
        evaluated beyond the normal distribution function.

    """
    return 0.5 * math.erfc(x / _SQRT2)


@_equation("EQ-MEAS-CONF-081")
def _normal_mass(a: float, b: float) -> float:
    """Return the standard normal mass of ``(a, b)`` with its relative accuracy.

    Args:
        a: Lower limit, possibly ``-inf``.
        b: Upper limit, possibly ``inf``.

    Returns:
        ``Phi(b) - Phi(a)``, zero when ``b <= a``. A difference of tail
        probabilities on one side of zero loses digits when the limits are
        close, so a narrow interval is integrated by a five-point rule
        instead; the relative accuracy is a few units of rounding.

    References:
        [EQ-MEAS-CONF-081]. No mathematical equation of the registry is
        evaluated beyond the normal distribution function.

    """
    if not b > a:
        return 0.0
    if b <= 0.0:
        a, b = -b, -a
    if a >= 0.0:
        width = b - a
        if width * (1.0 + a) < 0.05:
            half = 0.5 * width
            mid = a + half
            acc = math.fsum(w * math.exp(-0.5 * (mid + half * x) ** 2) for x, w in _GL5)
            return half * acc / _SQRT_TWO_PI
        return _normal_upper(a) - _normal_upper(b)
    return _phi(b) - _phi(a)


@_equation("EQ-MEAS-CONF-081")
def _kronrod(
    f: Callable[[float], tuple[float, float]], a: float, b: float
) -> tuple[float, float, float]:
    """Return a Gauss-Kronrod 7/15 estimate on ``[a, b]`` of a pair of integrands.

    Args:
        f: Function returning the pair ``(value, spread)`` of two integrands.
        a: Lower limit.
        b: Upper limit above ``a``.

    Returns:
        The 15-point estimate of the first integral, the absolute difference
        to the 7-point estimate (the error estimate) and the 15-point
        estimate of the second integral.

    References:
        [EQ-MEAS-CONF-081]. No mathematical equation of the registry is
        evaluated beyond a quadrature rule.

    """
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    c1, c2 = f(mid)
    kron = [_GK_CENTRE * c1]
    gauss = [_G_CENTRE * c1]
    second = [_GK_CENTRE * c2]
    for j, (x, w) in enumerate(zip(_GK_NODES, _GK_WEIGHTS, strict=True)):
        for sign in (-1.0, 1.0):
            v1, v2 = f(mid + sign * half * x)
            kron.append(w * v1)
            second.append(w * v2)
            if j % 2 == 1:
                gauss.append(_G_WEIGHTS[j // 2] * v1)
    value = half * math.fsum(kron)
    return value, abs(value - half * math.fsum(gauss)), half * math.fsum(second)


@_equation("EQ-MEAS-CONF-081")
def _adaptive(
    f: Callable[[float], tuple[float, float]],
    edges: Sequence[float],
    rtol: float,
    panels: int,
) -> tuple[float, float, float]:
    """Return the integral of a pair of integrands by adaptive Gauss-Kronrod rules.

    Args:
        f: Function returning ``(value, spread)``.
        edges: Increasing panel limits where the integrand may have a kink.
        rtol: Relative tolerance of the first integral.
        panels: Largest number of panels.

    Returns:
        The first integral, the sum of the error estimates of its panels
        (not a bound) and the second integral.

    References:
        [EQ-MEAS-CONF-081]. No mathematical equation of the registry is
        evaluated beyond a quadrature rule.

    """
    parts = [
        (a, b, *_kronrod(f, a, b)) for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    while True:
        total = math.fsum(p[2] for p in parts)
        error = math.fsum(p[3] for p in parts)
        if error <= rtol * abs(total) or len(parts) >= panels:
            return total, error, math.fsum(p[4] for p in parts)
        worst = max(range(len(parts)), key=lambda n: parts[n][3])
        a, b = parts[worst][0], parts[worst][1]
        m = 0.5 * (a + b)
        parts[worst : worst + 1] = [
            (a, m, *_kronrod(f, a, m)),
            (m, b, *_kronrod(f, m, b)),
        ]


@_equation("EQ-MEAS-CONF-081")
def _complement_basis(u: Vec) -> list[Vec]:
    """Return an orthonormal basis of the hyperplane orthogonal to a unit vector.

    Args:
        u: Unit vector of length ``k >= 2``.

    Returns:
        ``k - 1`` orthonormal vectors orthogonal to ``u``, from the
        coordinate vectors by two passes of Gram-Schmidt.

    References:
        [EQ-MEAS-CONF-081]. No mathematical equation of the registry is
        evaluated beyond an orthogonal basis.

    """
    k = len(u)
    pivot = max(range(k), key=lambda j: abs(u[j]))
    basis: list[Vec] = []
    for j in range(k):
        if j == pivot:
            continue
        v = [1.0 if i == j else 0.0 for i in range(k)]
        for _ in range(2):
            for q in (u, *basis):
                dot = math.fsum(x * y for x, y in zip(v, q, strict=True))
                v = [x - dot * y for x, y in zip(v, q, strict=True)]
        norm = math.sqrt(math.fsum(x * x for x in v))
        basis.append(tuple(x / norm for x in v))
    return basis


class _FacePiece:
    """The piece of the complement that leaves through one face first.

    With the law standardised and every face written as ``u'z <= c`` with a
    unit normal, the piece of face ``i`` is ``{u_i'z > c_i and u_j'z <= c_j
    for j < i}``. In the coordinate ``t = u_i'z`` and the ``k - 1`` coordinates
    ``w`` orthogonal to ``u_i`` (independent of ``t`` and standard normal) the
    face ``j`` reads ``v_j'w <= (c_j - rho_j t) / s_j`` with ``rho_j = u_j'u_i``
    and ``s_j = |u_j - rho_j u_i|``; a face with ``s_j`` at most ``_PARALLEL``
    only limits ``t``.

    Args:
        face: Unit normal and offset ``(u_i, c_i)``.
        earlier: The faces ``j < i``.

    References:
        [EQ-MEAS-CONF-081].

    """

    @_equation("EQ-MEAS-CONF-081")
    def __init__(self, face: Face, earlier: Sequence[Face]) -> None:
        """Reduce the earlier faces to limits of ``t`` and inner inequalities.

        References:
            [EQ-MEAS-CONF-081]. No mathematical equation of the registry is
            evaluated beyond the change of coordinates.

        """
        u, c = face
        k = len(u)
        self.k = k
        self.low = c
        self.high = math.inf
        self.slack = 0.0
        self.rows: list[Vec] = []
        self.lines: list[tuple[float, float, float]] = []
        basis = _complement_basis(u) if k >= 3 else []
        for v, d in earlier:
            rho = math.fsum(x * y for x, y in zip(u, v, strict=True))
            sigma = 1.0
            comps: list[float] = []
            if k == 1:
                s = 0.0
            elif k == 2:
                w = v[1] * u[0] - v[0] * u[1]
                s = abs(w)
                sigma = 1.0 if w > 0.0 else -1.0
            else:
                comps = [
                    math.fsum(x * y for x, y in zip(q, v, strict=True)) for q in basis
                ]
                s = math.sqrt(math.fsum(x * x for x in comps))
            if s <= _PARALLEL:
                if rho > 0.0:
                    self.high = min(self.high, d / rho)
                else:
                    self.low = max(self.low, d / rho)
                self.slack = max(self.slack, s)
                continue
            self.lines.append((sigma, d / s, -rho / s))
            if k >= 3:
                self.rows.append(tuple(x / s for x in comps))

    @property
    @_equation("EQ-MEAS-CONF-081")
    def empty(self) -> bool:
        """Return whether the window of ``t`` is empty.

        References:
            [EQ-MEAS-CONF-081]. No mathematical equation is evaluated.

        """
        return not self.high > self.low

    @_equation("EQ-MEAS-CONF-081")
    def inner(self, t: float) -> tuple[float, float]:
        """Return the probability of the inner polyhedron at ``t`` and its spread.

        Args:
            t: Value of the coordinate of the face.

        Returns:
            For two dimensions the exact mass of the interval left for the
            orthogonal coordinate and zero. Otherwise ``1`` minus the
            face-wise complement of the inner polyhedron in ``k - 1``
            dimensions under the standard normal law, with the estimated
            absolute error of that complement: the inner value is needed to
            an absolute accuracy only, because it multiplies the density.

        References:
            [EQ-MEAS-CONF-081].

        """
        if self.k == 2:
            lo, hi = -math.inf, math.inf
            for sigma, alpha, beta in self.lines:
                r = alpha + beta * t
                if sigma > 0.0:
                    hi = min(hi, r)
                else:
                    lo = max(lo, -r)
            return _normal_mass(lo, hi), 0.0
        inner = sorted(
            (
                (row, alpha + beta * t)
                for row, (_, alpha, beta) in zip(self.rows, self.lines, strict=True)
            ),
            key=lambda f: f[1],
        )
        risk, error, _ = _split_risk(inner)
        return min(max(1.0 - risk, 0.0), 1.0), error + 2.0 * _EPS

    @_equation("EQ-MEAS-CONF-081")
    def kinks(self, start: float, stop: float) -> list[float]:
        """Return the values of ``t`` in ``(start, stop)`` where the inner factor kinks.

        Args:
            start: Lower end of the window.
            stop: Upper end of the window.

        Returns:
            For two dimensions the abscissae where two of the bounds of the
            interval for the orthogonal coordinate cross; empty otherwise.

        References:
            [EQ-MEAS-CONF-081]. No mathematical equation of the registry is
            evaluated beyond the crossing of two lines.

        """
        out: list[float] = []
        if self.k != 2:
            return out
        for n, (sa, aa, ba) in enumerate(self.lines):
            for sb, ab, bb in self.lines[n + 1 :]:
                slope = sb * bb - sa * ba
                if slope != 0.0:
                    t = (sa * aa - sb * ab) / slope
                    if start < t < stop:
                        out.append(t)
        return out


@_equation("EQ-MEAS-CONF-081")
def _piece_integral(piece: _FacePiece) -> tuple[float, float, float]:
    """Return the probability of one piece with its quadrature and inner errors.

    Args:
        piece: The piece of the complement of one face.

    Returns:
        ``(value, quadrature error, inner error)`` of
        ``int phi(t) F(t) dt`` over the window of ``t``, where ``F`` is the
        probability of the inner polyhedron. The integrand is positive; the
        outer integral starts at the lower end ``t0`` of the window, is
        written in ``x = t - t0`` with the factor ``phi(t0)`` taken out, and
        stops where the normal density is below ``1e-21`` of its start
        [EQ-MEAS-CONF-081].

    References:
        [EQ-MEAS-CONF-081].

    """
    t0 = piece.low
    if not piece.lines:
        return _normal_mass(t0, piece.high), 0.0, 0.0
    stop = min(piece.high, math.sqrt(max(t0, 0.0) ** 2 + 100.0))
    if not stop > t0:
        return 0.0, 0.0, 0.0
    span = stop - t0
    if t0 > 0.0:
        scale = math.exp(-0.5 * t0 * t0) / _SQRT_TWO_PI

        def weight(x: float) -> float:
            """Return ``phi(t0 + x) / phi(t0)``.

            References:
                [EQ-MEAS-CONF-081]. No mathematical equation is evaluated
                beyond the normal density.

            """
            return math.exp(-t0 * x - 0.5 * x * x)

    else:
        scale = 1.0

        def weight(x: float) -> float:
            """Return ``phi(t0 + x)``.

            References:
                [EQ-MEAS-CONF-081]. No mathematical equation is evaluated
                beyond the normal density.

            """
            return math.exp(-0.5 * (t0 + x) ** 2) / _SQRT_TWO_PI

    def integrand(x: float) -> tuple[float, float]:
        """Return the weighted inner probability and its weighted spread.

        References:
            [EQ-MEAS-CONF-081]. No mathematical equation is evaluated
            beyond the normal density.

        """
        value, spread = piece.inner(t0 + x)
        w = weight(x)
        return value * w, spread * w

    cuts = {0.0, span}
    cuts.update(span * 0.5**n for n in range(1, 6))
    cuts.update(t - t0 for t in piece.kinks(t0, stop))
    rtol, panels = _OUTER_PLANE if piece.k == 2 else _OUTER_SPACE
    value, error, spread = _adaptive(integrand, sorted(cuts), rtol, panels)
    return scale * value, scale * error, scale * spread


@_equation("EQ-MEAS-CONF-080")
def _faces(
    mean: Vec, covariance: Mat, rows: Sequence[Vec], offsets: Sequence[float]
) -> list[Face]:
    """Return the faces of a polyhedron in the standardised coordinates.

    Args:
        mean: Mean of the normal vector.
        covariance: Symmetric positive definite covariance.
        rows: Inequality normals.
        offsets: Right-hand sides.

    Returns:
        ``(u, c)`` with ``u'z <= c`` for ``X = m + C z``, ``u`` of unit length,
        sorted by increasing ``c`` (stable) [EQ-MEAS-CONF-080].

    References:
        [EQ-MEAS-CONF-080].

    """
    d = len(mean)
    low = cholesky(covariance)
    faces: list[Face] = []
    for a, b in zip(rows, offsets, strict=True):
        g = tuple(math.fsum(low[i][j] * a[i] for i in range(j, d)) for j in range(d))
        norm = math.sqrt(math.fsum(x * x for x in g))
        h = b - math.fsum(a[i] * mean[i] for i in range(d))
        faces.append((tuple(x / norm for x in g), h / norm))
    faces.sort(key=lambda f: f[1])
    return faces


@_equation("EQ-MEAS-CONF-081")
def _split_risk(faces: Sequence[Face], /) -> tuple[float, float, float]:
    """Return the probability of the complement of standardised faces.

    The complement of ``{z : u_i'z <= c_i}`` under the standard normal law is
    the disjoint union of the pieces of the faces taken in the given order,
    which should be one of increasing ``c``; the probability of the piece of
    face ``i`` is ``int_{t > c_i} phi(t) F_i(t) dt`` with ``F_i`` the
    probability of the polyhedron of the earlier faces in one dimension less
    under the conditional law given ``u_i'z = t``. Every term is positive, so
    a small risk keeps its relative accuracy [EQ-MEAS-CONF-081].

    Args:
        faces: Unit normals and offsets ``(u_i, c_i)``.

    Returns:
        ``(risk, error, resolution)``: the probability of the complement, the
        sum of the quadrature error estimates and of the inner errors carried
        through the outer integral, and the absolute error the value may
        carry (three inner errors, the quadrature error estimates, the
        neglected tilt of nearly parallel faces, the rounding of the
        standardised offsets, which moves a tail probability by about
        ``c^2`` units of rounding, and a few units of rounding of the
        value); none of them is a bound.

    References:
        [EQ-MEAS-CONF-081].

    """
    values: list[float] = []
    quad = 0.0
    spread = 0.0
    tilt = 0.0
    for n, face in enumerate(faces):
        piece = _FacePiece(face, faces[:n])
        if piece.empty:
            continue
        value, error, spr = _piece_integral(piece)
        values.append(value)
        quad += error
        spread += spr
        lean = 1.0 + abs(piece.low)
        tilt += (4.0 * piece.slack + 8.0 * _EPS * lean) * lean * value
    risk = min(math.fsum(values), 1.0)
    return (
        risk,
        quad + spread,
        quad + 3.0 * spread + tilt + 16.0 * _EPS * risk,
    )


@_equation("EQ-MEAS-CONF-081")
def _complement_risk(
    mean: Vec, covariance: Mat, rows: Sequence[Vec], offsets: Sequence[float]
) -> tuple[float, float, float]:
    """Return the probability of the complement of a polyhedron without subtraction.

    Args:
        mean: Mean of the normal vector.
        covariance: Symmetric positive definite covariance.
        rows: Inequality normals.
        offsets: Right-hand sides.

    Returns:
        ``(risk, error, resolution)`` of the disjoint pieces of the
        complement, one per face, as in :func:`_split_risk`.

    References:
        [EQ-MEAS-CONF-081].

    """
    return _split_risk(_faces(mean, covariance, rows, offsets))


@_equation("EQ-MEAS-CONF-081")
def _union_bracket(
    mean: Vec, covariance: Mat, rows: Sequence[Vec], offsets: Sequence[float]
) -> tuple[float, float, float]:
    """Return a lower and an upper bound of the probability of the complement.

    The complement of a polyhedron is the union of the half-spaces beyond its
    faces, so its probability is at least the largest and at most the sum of
    the normal tails ``Q(c_i)`` of the standardised offsets
    [EQ-MEAS-CONF-081]. Both bounds hold in every dimension and cost one tail
    per face; they are close when one face carries the risk.

    Args:
        mean: Mean of the normal vector.
        covariance: Symmetric positive definite covariance.
        rows: Inequality normals.
        offsets: Right-hand sides.

    Returns:
        ``(lower, upper, rounding)`` with ``upper`` at most one. The rounding
        of a standardised offset moves a tail by about ``c^2`` units of
        rounding; the bounds do not include it, and ``rounding`` is that
        allowance for the upper bound.

    References:
        [EQ-MEAS-CONF-081].

    """
    faces = _faces(mean, covariance, rows, offsets)
    tails = [_normal_upper(c) for _, c in faces]
    upper = min(math.fsum(tails), 1.0)
    lean = 1.0 + abs(faces[0][1])
    return max(tails), upper, 8.0 * _EPS * lean * lean * upper


@_equation("EQ-MEAS-CONF-081")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1.1 and 9.3.2, Eq. (4)",
    review="equation_read",
    relation="background",
    note=(
        "Conditional mass in a polyhedron generalizes the scalar tolerance "
        "probability."
    ),
)
@_scientific_method(
    "uncertis.polyhedron_specific_risk",
    operation="engineering.risk.specific_conformance",
)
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
    probabilities and its risk keeps its relative accuracy far into the tail.
    For any other polyhedron the risk is first ``1 - P`` of a lattice
    estimate; when the resolution of that difference exceeds a fraction
    ``tau`` of the risk (``tau = 1e-9`` for ``k <= 2``, ``1e-2`` for
    ``k >= 3``, where the next evaluation is dearer), the complement is also
    computed face by face from positive integrands (the disjoint pieces
    ``{a_i'q > b_i, a_j'q <= b_j for j < i}``, one outer integral each over
    the standardised coordinate of the face, with the inner factor in closed
    form for ``k = 2`` and the same construction one dimension lower for
    ``k >= 3``), and that value
    replaces the difference when its resolution is the smaller. Then the
    conformance probability is ``1 - consumer_risk`` and ``error_estimate``
    is the quadrature and lattice error estimate of the risk. A
    ``risk_resolution`` is an estimate of the absolute error, not a bound;
    a ``consumer_risk`` not above it is not resolved.

    The face-wise complement is computed for ``k <= 3`` only: one more
    dimension multiplies its cost by the number of faces times the nodes of
    an outer integral (minutes for a call with ``k = 4``). For ``k >= 4``
    the same test of the difference leads to the two bounds
    ``max_i Q(c_i) <= risk <= sum_i Q(c_i)`` of the normal tails of the
    standardised offsets of the faces. When they are closer together than
    the resolution of the difference, or the difference lies outside them,
    ``consumer_risk`` is the upper bound, which errs on the side of the
    consumer, and ``risk_resolution`` and ``error_estimate`` are the
    distance between the bounds with an allowance for the rounding of the
    offsets, so the risk lies in
    ``[consumer_risk - risk_resolution, consumer_risk]`` up to that rounding.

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
        [EQ-MEAS-CONF-081], [REF-JCGM-106-2012, Sections 7.1.1 and 9.3.2, Eq. (4)].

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
    risk, resolution = 1.0 - p.value, max(_EPS, 3.0 * p.error_estimate)
    k_trigger = _TAIL_TRIGGER_PLANE if k <= 2 else _TAIL_TRIGGER_SPACE
    if resolution > k_trigger * risk and k <= _SPLIT_DIMENSION:
        tail, estimate, tail_resolution = _complement_risk(
            m,
            s,
            tolerance_region.normals,
            tolerance_region.offsets,
        )
        if tail_resolution < resolution:
            return PolyhedronSpecificRisk(
                m, s, 1.0 - tail, tail, 1.0 - tail, accepted, estimate, tail_resolution
            )
    elif resolution > k_trigger * risk:
        lower, upper, rounding = _union_bracket(
            m, s, tolerance_region.normals, tolerance_region.offsets
        )
        width = upper - lower + rounding
        if width < resolution or not lower <= risk <= upper:
            return PolyhedronSpecificRisk(
                m, s, 1.0 - upper, upper, 1.0 - upper, accepted, width, width
            )
    return PolyhedronSpecificRisk(
        m, s, p.value, risk, p.value, accepted, p.error_estimate, resolution
    )


@_equation("EQ-MEAS-CONF-081")
def _outside_bounds(
    mean: Vec,
    covariance: Mat,
    region: Polyhedron,
    sharp: bool,
) -> tuple[float, float, float | None]:
    """Return bounds of the probability that a normal vector leaves a polyhedron.

    Args:
        mean: Mean of the normal vector.
        covariance: Symmetric positive definite covariance.
        region: The polyhedron.
        sharp: Whether to compute the face-wise complement, which is done in
            at most three dimensions.

    Returns:
        ``(lower, upper, value)``. Without ``sharp`` the bounds are the
        largest and the sum of the normal tails of the faces, widened by the
        rounding allowance, and ``value`` is ``None``. With it they are the
        face-wise complement less and plus its resolution, and ``value`` is
        that complement [EQ-MEAS-CONF-081].

    References:
        [EQ-MEAS-CONF-081].

    """
    if sharp:
        value, _, resolution = _complement_risk(
            mean, covariance, region.normals, region.offsets
        )
        return max(value - resolution, 0.0), min(value + resolution, 1.0), value
    lower, upper, rounding = _union_bracket(
        mean, covariance, region.normals, region.offsets
    )
    return max(lower - rounding, 0.0), min(upper + rounding, 1.0), None


@_equation("EQ-MEAS-CONF-082")
def _bounded_risks(
    plain: tuple[float, float, float, float],
    outside_tolerance: tuple[float, float, float | None],
    outside_acceptance: tuple[float, float, float | None],
    floor: float,
) -> tuple[float, float, float, float]:
    """Return the global risks held inside their bounds, with their errors.

    The consumer's risk is at most ``P(q outside T)`` and the producer's at
    most ``P(y outside A)``, and their difference is the difference of those
    two probabilities, because ``P(accept) - P(conform)`` is
    [EQ-MEAS-CONF-082]. So each risk lies between ``max(0, own - other)`` and
    ``own``, with ``own`` and ``other`` the two outside probabilities, and
    the larger risk is the smaller one plus the difference.

    Args:
        plain: Consumer's and producer's risk as differences of lattice
            estimates and their standard errors.
        outside_tolerance: Bounds and, if computed, value of
            ``P(q outside T)`` from :func:`_outside_bounds`.
        outside_acceptance: The same for ``P(y outside A)``.
        floor: Probability below which the lattice has no point to see a
            region, one over its number of points.

    Returns:
        ``(consumer, producer, error_consumer, error_producer)``. A value
        outside its bounds is moved to the nearer one, and its error is then
        the larger of its standard error and the distance moved, at most the
        distance between the bounds. A risk whose upper bound is below
        ``floor`` cannot be resolved by the lattice: its error is the
        distance between its bounds, and when the two outside probabilities
        were computed the other risk is that risk plus their difference,
        with the error of the risk and of the difference.

    References:
        [EQ-MEAS-CONF-082].

    """
    consumer, producer, err_c, err_p = plain
    low_t, up_t, risk_t = outside_tolerance
    low_a, up_a, risk_a = outside_acceptance
    bounds_c = (max(low_t - up_a, 0.0), up_t)
    bounds_p = (max(low_a - up_t, 0.0), up_a)

    def held(
        value: float, error: float, bounds: tuple[float, float]
    ) -> tuple[float, float]:
        """Return a value moved into its bounds and its error.

        References:
            [EQ-MEAS-CONF-082]. No mathematical equation is evaluated.

        """
        inside = min(max(value, bounds[0]), bounds[1])
        width = bounds[1] - bounds[0]
        if bounds[1] < floor:
            return inside, width
        if inside != value:
            return inside, min(width, max(error, abs(inside - value)))
        return inside, error

    consumer, err_c = held(consumer, err_c, bounds_c)
    producer, err_p = held(producer, err_p, bounds_p)
    if risk_t is not None and risk_a is not None:
        gap = risk_t - risk_a
        slack = (up_t - low_t + up_a - low_a) / 2.0
        if up_a <= up_t and gap >= 0.0:
            consumer, err_c = producer + gap, err_p + slack
        elif up_t < up_a and gap <= 0.0:
            producer, err_p = consumer - gap, err_c + slack
    return consumer, producer, err_c, err_p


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
            standard errors of its terms added in quadrature); where the
            lattice cannot resolve the risk, the distance between the
            bounds of the risk (see :func:`polyhedron_global_risks`).
        error_producer: The same for ``producer_risk``.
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


@_equation("EQ-MEAS-CONF-082")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The event integrals generalize to polyhedral tolerance and acceptance "
        "sets."
    ),
)
@_scientific_method(
    "uncertis.polyhedron_global_risks", operation="engineering.conformity.global_risks"
)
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

    A difference of lattice estimates does not resolve a small risk, and the
    lattice has no point in a region of probability below one over its
    number of points, where its standard error is zero although the value is
    wrong. Each risk is therefore held between bounds that need no lattice:
    the consumer's risk is at most ``P(q outside T)``, the producer's at
    most ``P(y outside A)``, and their difference equals the difference of
    those two probabilities. A value outside its bounds is moved to the
    nearer one, so no risk is negative, and its error is then the larger of
    its standard error and the distance moved, at most the distance between
    the bounds. When the upper bound of a risk is below one over the
    number of lattice points, its error is the distance between
    its bounds; in at most three dimensions the two outside probabilities
    are then computed face by face (as for the specific risk) and the other
    risk is that risk plus their difference. In four or more dimensions the
    bounds are the largest and the sum of the normal tails of the faces. A
    risk not above its error is not resolved; the smaller of two risks far
    in the tail is bounded, not computed. ``accept_and_conform`` and the two
    probabilities stay the lattice estimates.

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
    plain = (
        p_acc.value - both.value,
        p_conf.value - both.value,
        math.hypot(p_acc.error_estimate, both.error_estimate),
        math.hypot(p_conf.error_estimate, both.error_estimate),
    )
    floor = 1.0 / (lattice_points * lattice_copies)
    out_t = _outside_bounds(mu, sq, tolerance, False)
    out_a = _outside_bounds(mu, sy, acceptance, False)
    if min(out_t[1], out_a[1]) < floor and k <= _SPLIT_DIMENSION:
        out_t = _outside_bounds(mu, sq, tolerance, True)
        out_a = _outside_bounds(mu, sy, acceptance, True)
    consumer, producer, error_consumer, error_producer = _bounded_risks(
        plain, out_t, out_a, floor
    )
    return PolyhedronGlobalRisks(
        consumer,
        producer,
        p_acc.value,
        p_conf.value,
        both.value,
        consumer / p_acc.value if p_acc.value > 0.0 else float("nan"),
        error_consumer,
        error_producer,
        both.error_estimate,
    )
