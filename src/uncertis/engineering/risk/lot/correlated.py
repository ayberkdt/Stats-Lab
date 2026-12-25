"""Lot-level conformity risks of several items with correlated values and errors.

A lot of ``k`` items has true values ``q ~ N(mu, Sigma_q)`` and readings
``y = q + e`` with errors ``e ~ N(0, Sigma_e)`` independent of ``q``. The lot
is accepted when every reading lies in its acceptance interval and is
conforming when every true value lies in its tolerance interval. This module
extends the pair of :mod:`uncertis.engineering.risk.conformity.two_sided` to any ``k``
(derived here).

*Box probability of a normal vector.* Every risk is a difference of
rectangle probabilities of a multivariate normal law:
``P(accept)`` of ``y``, ``P(conform)`` of ``q`` and ``P(accept and conform)``
of the ``2k`` vector ``(q, y)``, whose covariance is
``[[Sigma_q, Sigma_q], [Sigma_q, Sigma_q + Sigma_e]]``
[EQ-MEAS-CONF-040]. A rectangle probability is evaluated by separation of
variables along the Cholesky factor, a nested integral whose limits are
conditional limits and whose last level is a difference of two normal
distribution functions. Two deterministic rules integrate the outer levels:
a tensor Gauss-Legendre rule on the Gaussian-weighted integrand, whose error
falls geometrically with the order (used while the number of nodes stays
within a budget), and a fixed Korobov lattice with fixed shifts on the
unit cube after the inverse normal transformation, whose error is only
estimated from the spread of its shifted copies.

*Block factorisation.* Items that share no process correlation and no error
correlation with the others form independent blocks, and every probability is
a product over blocks, so a lot of independent items costs ``k`` two-
dimensional problems and equals the product of the single-item results
[EQ-MEAS-CONF-041].

*Lot risks.* The consumer's risk is ``P(accept) - P(accept and conform)`` and
the producer's ``P(conform) - P(accept and conform)``. At ``k = 2`` they equal
:func:`uncertis.engineering.risk.pair_global_risks` [EQ-MEAS-CONF-041]. The
subtraction is only the definition: its result carries an absolute error of
about ``1e-13`` from the rectangle rules, so a risk below ``1e-9`` would have
no correct digit. Each independent block therefore yields its own risk as a
sum of positive terms (the integral over the event itself for a single item,
the probabilities of disjoint rectangles for a larger block when the
difference is small against its minuend), and the lot risk is the sum over the
blocks of ``(prod_{b' < b} P(A_b')) r_b (prod_{b' > b} P(A_b' and C_b'))``,
which is the telescoping form of ``prod P(A_b) - prod P(A_b and C_b)``
[EQ-MEAS-CONF-041].

References:
    [EQ-MEAS-CONF-040], [EQ-MEAS-CONF-041], [REF-JCGM-106-2012,
    Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.engineering.risk.conformity.nonnormal import _cholesky
from uncertis.engineering.risk.conformity.scalar import (
    _DIRECT_FLOOR,
    _direct_global_risks,
    _global_risk_parts,
    _legendre_rule,
)
from uncertis.stats.distributions._continuous import log_normal_interval_mass

__all__ = [
    "BoxProbability",
    "LotGlobalRisks",
    "LotModel",
    "lot_global_risks",
    "normal_box_probability",
]

_STANDARD = NormalDist()
_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_TRUNCATION = 7.5
# Korobov generators ``a`` for ``z_j = a^j mod N / N`` found at development time by
# minimising the worst-case-type criterion
# ``mean_n prod_j (1 + 2 pi^2 B_2({n z_j}) / j^2) - 1`` (``B_2(x) = x^2 - x +
# 1/6``) over all ``a`` for ``N = 4093`` and over 1,500 seeded candidates for
# ``N = 16381``; the entry ``i`` is for ``i + 1`` integration levels. The
# criterion is a classical one that was not read in this work; it only chooses
# among valid generators and never enters the value of a result.
_KOROBOV: dict[int, tuple[int, ...]] = {
    4093: (2, 1210, 1838, 2578, 1802, 2291, 1905, 3643, 450, 450, 450, 3643)
    + (450,) * 7,
    16381: (3900, 9613, 12724, 12160, 2817, 7392, 13850, 3728, 6711, 6711, 6711)
    + (4574, 7957, 12773)
    + (7957,) * 5,
}
_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67)


@_equation("EQ-MEAS-CONF-040")
def _phi(x: float) -> float:
    """Return the standard normal distribution function, keeping tail accuracy.

    Args:
        x: Argument, possibly infinite.

    Returns:
        ``Phi(x)`` through the complementary error function.

    References:
        [EQ-MEAS-CONF-040]. No mathematical equation of the registry is
        evaluated beyond the normal distribution function.

    """
    if x == math.inf:
        return 1.0
    if x == -math.inf:
        return 0.0
    return 0.5 * math.erfc(-x / _SQRT2)


@_equation("EQ-MEAS-CONF-040")
def _interval_mass(a: float, b: float) -> float:
    """Return ``Phi(b) - Phi(a)`` from the tail on which it is accurate.

    Args:
        a: Lower limit, possibly ``-inf``.
        b: Upper limit, possibly ``inf``, not below ``a``.

    Returns:
        The standard normal mass of ``(a, b)``.

    References:
        [EQ-MEAS-CONF-040]. No mathematical equation of the registry is
        evaluated beyond the normal distribution function.

    """
    if a > 0.0:
        return _phi(-a) - _phi(-b)
    return _phi(b) - _phi(a)


@dataclass(frozen=True)
class BoxProbability:
    """A rectangle probability of a normal vector with its numerical error.

    Args:
        value: The probability.
        error_estimate: Estimated absolute error of ``value``. For the tensor
            rule it is the difference to a rule with three quarters of the
            nodes, in :func:`normal_box_probability` plus a bound of the mass
            outside the windows of the levels; for the lattice it is the
            standard error of the shifted copies. Neither is a guaranteed
            bound.
        method: ``"tensor"``, ``"lattice"`` or ``"closed form"``.
        evaluations: Number of integrand evaluations.
        dimension: Dimension of the vector.

    References:
        [EQ-MEAS-CONF-040].

    """

    value: float
    error_estimate: float
    method: str
    evaluations: int
    dimension: int


@_equation("EQ-MEAS-CONF-040")
def _window(a: float, b: float, wide: bool) -> tuple[float, float]:
    """Return the part of a conditional interval that an outer level integrates.

    Args:
        a: Lower conditional limit.
        b: Upper conditional limit, above ``a``.
        wide: Keep the whole mass of an interval far in a tail.

    Returns:
        The interval cut at 7.5 standard deviations or, when ``wide`` is true,
        at 7.5 beyond zero or beyond the limit nearer to zero: the weight
        ``exp(-t^2 / 2)`` of a limit beyond zero falls by ``exp(-28)`` in the
        next 7.5 units past the limit, so an interval far in a tail keeps its
        mass in the window instead of being cut away [EQ-MEAS-CONF-040].

    References:
        [EQ-MEAS-CONF-040].

    """
    if wide:
        a = max(a, -_TRUNCATION if b >= 0.0 else -math.hypot(b, _TRUNCATION))
        b = min(b, _TRUNCATION if a <= 0.0 else math.hypot(a, _TRUNCATION))
    else:
        a = max(a, -_TRUNCATION)
        b = min(b, _TRUNCATION)
    return a, b


@_equation("EQ-MEAS-CONF-040")
def _outside_window(
    chol: list[list[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    nodes_per_level: int,
    wide: bool,
) -> float:
    """Return a bound of the probability that the windows of the rule omit.

    Args:
        chol: Lower Cholesky factor of the covariance.
        lower: Lower limits of the centred vector.
        upper: Upper limits of the centred vector.
        nodes_per_level: Gauss-Legendre nodes per outer level.
        wide: Window of the outer levels (see :func:`_window`).

    Returns:
        ``B_1`` of ``B_i = M_i + int phi(z_i) B_{i+1} dz_i`` over the window
        of level ``i``, with ``M_i`` the standard normal mass of the
        conditional interval outside its window and ``B_d = 0``. The inner
        integral is a probability, so the part of the value that level ``i``
        omits is at most ``M_i``; the integrals over the windows use the rule
        of the probability itself (derived here, [EQ-MEAS-CONF-040]).

    References:
        [EQ-MEAS-CONF-040].

    """
    d = len(chol)
    nodes, weights = _legendre_rule(nodes_per_level)
    z = [0.0] * d

    def level(i: int) -> float:
        """Return the bound of the mass omitted from level ``i`` onwards.

        References:
            [EQ-MEAS-CONF-040].

        """
        if i == d - 1:
            return 0.0
        row = chol[i]
        shift = 0.0
        for j in range(i):
            shift += row[j] * z[j]
        a = (lower[i] - shift) / row[i]
        b = (upper[i] - shift) / row[i]
        if not b > a:
            return 0.0
        lo, hi = _window(a, b, wide)
        if not hi > lo:
            return _interval_mass(a, b)
        outside = 0.0
        if lo > a:
            outside += _interval_mass(a, lo)
        if hi < b:
            outside += _interval_mass(hi, b)
        if i == d - 2:
            return outside
        half = 0.5 * (hi - lo)
        mid = 0.5 * (lo + hi)
        total = 0.0
        for x, w in zip(nodes, weights, strict=True):
            t = mid + half * x
            z[i] = t
            total += w * math.exp(-0.5 * t * t) * level(i + 1)
        return outside + half * total / _SQRT_2PI

    return level(0)


@_equation("EQ-MEAS-CONF-040")
def _tail_first(
    lower: Sequence[float], upper: Sequence[float], scale: Sequence[float]
) -> list[int]:
    """Return the coordinates with a limit, those that exclude the mean first.

    Args:
        lower: Lower limits of the centred vector.
        upper: Upper limits of the centred vector.
        scale: Standard deviations of the coordinates.

    Returns:
        The indices of the coordinates with at least one finite limit: first
        those whose interval does not contain zero, the one whose nearer
        limit is the most standard deviations away first, then the others in
        the given order. A coordinate without a limit is integrated exactly
        by leaving it out, and every order gives the same probability; this
        one conditions the wide intervals on the tail values instead of
        cutting them at 7.5 standard deviations of their own law, where the
        mass that goes with a correlated tail value is missed. It is a rule
        chosen here, not a result of the literature, and it does not prove
        that no window cuts mass: :func:`_outside_window` bounds what is cut
        [EQ-MEAS-CONF-040].

    References:
        [EQ-MEAS-CONF-040].

    """
    depth = [max(lower[i], -upper[i]) / scale[i] for i in range(len(scale))]
    kept = [i for i in range(len(scale)) if lower[i] > -math.inf or upper[i] < math.inf]
    tail = sorted(
        (i for i in kept if depth[i] > 0.0), key=depth.__getitem__, reverse=True
    )
    return tail + [i for i in kept if not depth[i] > 0.0]


@_equation("EQ-MEAS-CONF-040")
def _tensor(
    chol: list[list[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    nodes_per_level: int,
    wide: bool = False,
) -> float:
    """Return the box probability by nested Gauss-Legendre quadrature.

    Args:
        chol: Lower Cholesky factor of the covariance.
        lower: Lower limits of the centred vector.
        upper: Upper limits of the centred vector.
        nodes_per_level: Gauss-Legendre nodes per outer level.
        wide: Keep the whole mass of a region far in a tail (see Returns).

    Returns:
        ``int phi(z_1) ... phi(z_{d-1}) [Phi(b_d) - Phi(a_d)] dz`` over the
        conditional limits, each cut to the window of :func:`_window`, with
        the last level exact [EQ-MEAS-CONF-040].

    References:
        [EQ-MEAS-CONF-040].

    """
    d = len(chol)
    nodes, weights = _legendre_rule(nodes_per_level)
    z = [0.0] * d

    def level(i: int) -> float:
        """Return the conditional integral from level ``i`` onwards.

        References:
            [EQ-MEAS-CONF-040].

        """
        row = chol[i]
        shift = 0.0
        for j in range(i):
            shift += row[j] * z[j]
        a = (lower[i] - shift) / row[i]
        b = (upper[i] - shift) / row[i]
        if not b > a:
            return 0.0
        if i == d - 1:
            return _interval_mass(a, b)
        a, b = _window(a, b, wide)
        if not b > a:
            return 0.0
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        total = 0.0
        for x, w in zip(nodes, weights, strict=True):
            t = mid + half * x
            z[i] = t
            total += w * math.exp(-0.5 * t * t) * level(i + 1)
        return half * total / _SQRT_2PI

    return level(0)


@_equation("EQ-MEAS-CONF-040")
def _lattice(
    chol: list[list[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    points: int,
    copies: int,
) -> tuple[float, float]:
    """Return the box probability and its error by a shifted Korobov lattice.

    Args:
        chol: Lower Cholesky factor of the covariance.
        lower: Lower limits of the centred vector.
        upper: Upper limits of the centred vector.
        points: Lattice points per copy.
        copies: Number of shifted copies.

    Returns:
        The mean over the copies of the sample mean of the integrand of the
        separation of variables on the unit cube (tent-transformed lattice
        ``frac(i a^j / N + s_j)``) and the standard error of the copies
        [EQ-MEAS-CONF-040].

    References:
        [EQ-MEAS-CONF-040].

    """
    d = len(chol)
    dims = d - 1
    table = _KOROBOV[points]
    a = table[min(dims, len(table)) - 1]
    gen = [pow(a, j, points) / points for j in range(dims)]
    base = [math.sqrt(_PRIMES[j % len(_PRIMES)] + 0.5) % 1.0 for j in range(dims)]
    inv = _STANDARD.inv_cdf
    tiny = 1e-300
    top = 1.0 - 1e-16

    def integrand(w: list[float]) -> float:
        """Return the separation-of-variables integrand at ``w`` in the cube.

        References:
            [EQ-MEAS-CONF-040].

        """
        y = [0.0] * d
        prod = 1.0
        for i in range(d):
            row = chol[i]
            shift = 0.0
            for j in range(i):
                shift += row[j] * y[j]
            a = (lower[i] - shift) / row[i]
            b = (upper[i] - shift) / row[i]
            if not b > a:
                return 0.0
            flip = a > 0.0
            if flip:
                e, f = _phi(-b), _phi(-a)
            else:
                e, f = _phi(a), _phi(b)
            diff = f - e
            if diff <= 0.0:
                return 0.0
            prod *= diff
            if i < d - 1:
                p = min(max(e + w[i] * diff, tiny), top)
                y[i] = -inv(p) if flip else inv(p)
        return prod

    means: list[float] = []
    for c in range(copies):
        shifts = [((c + 1) * base[j]) % 1.0 for j in range(dims)]
        acc = 0.0
        for n in range(points):
            w = []
            for j in range(dims):
                x = (n * gen[j] + shifts[j]) % 1.0
                w.append(1.0 - abs(2.0 * x - 1.0))
            acc += integrand(w)
        means.append(acc / points)
    mean = sum(means) / copies
    if copies < 2:
        return mean, math.nan
    var = sum((m - mean) ** 2 for m in means) / (copies - 1)
    return mean, math.sqrt(var / copies)


@_equation("EQ-MEAS-CONF-040")
def _box_probability(
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    order: int = 64,
    max_evaluations: int = 400_000,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
    wide: bool = False,
    arrange: bool = False,
) -> BoxProbability:
    """Return ``P(lower <= X <= upper)`` for ``X ~ N(mean, covariance)``.

    By the Cholesky factor ``C`` the event is ``a_i <= sum_{j<=i} c_ij z_j
    <= b_i`` for independent standard normal ``z``. Integrating level by level
    gives conditional limits ``a_i' = (a_i - sum_{j<i} c_ij z_j) / c_ii`` and
    ``P = int_{a_1'}^{b_1'} phi(z_1) int ... [Phi(b_d') - Phi(a_d')] dz``,
    exact in the last level (derived here, [EQ-MEAS-CONF-040]). When the
    nested rule with at most ``max_evaluations`` nodes still has at least
    ten nodes per level it is used, with the error estimated against a rule
    of three quarters of the nodes; otherwise the shifted lattice rule is
    used and its error is the standard error of the copies. A dimension one
    problem is a difference of two distribution functions.

    Args:
        mean: Mean vector.
        covariance: Symmetric positive definite covariance.
        lower: Lower limits (may be ``-inf``).
        upper: Upper limits (may be ``inf``), above ``lower`` in each
            coordinate.
        order: Largest number of nodes per level of the tensor rule (at
            least 4).
        max_evaluations: Largest number of nodes of the tensor rule.
        lattice_points: Points per copy of the lattice rule, 4093 or 16381
            (the sizes with a stored generator).
        lattice_copies: Number of shifted copies, at least 2.
        wide: Window of the outer levels of the tensor rule (see
            :func:`_window`).
        arrange: Leave out the coordinates without a limit, integrate those
            that exclude the mean first (see :func:`_tail_first`) and add the
            bound of :func:`_outside_window` to the error of the tensor rule.

    Returns:
        The probability, its error estimate and the rule used.

    Raises:
        ValueError: If the sizes disagree, a limit pair is reversed or not
            a number, the covariance is not positive definite, or a rule
            parameter is out of range.

    References:
        [EQ-MEAS-CONF-040].

    """
    d = len(mean)
    if d < 1 or len(covariance) != d or len(lower) != d or len(upper) != d:
        raise ValueError("mean, covariance and limits must have one size")
    integer_at_least(order, "order", 4)
    integer_at_least(max_evaluations, "max_evaluations")
    integer_at_least(lattice_copies, "lattice_copies", 2)
    finite_entries(covariance, "covariance")
    if lattice_points not in _KOROBOV:
        raise ValueError(f"lattice_points must be one of {sorted(_KOROBOV)}")
    centred_lo: list[float] = []
    centred_hi: list[float] = []
    for i in range(d):
        m = require_finite_real(mean[i], name="mean")
        lo, hi = lower[i], upper[i]
        if math.isnan(lo) or math.isnan(hi) or not lo < hi:
            raise ValueError("each lower limit must be below its upper limit")
        centred_lo.append(lo - m)
        centred_hi.append(hi - m)
    chol = _cholesky(covariance)
    if arrange:
        scale = [math.sqrt(covariance[i][i]) for i in range(d)]
        places = _tail_first(centred_lo, centred_hi, scale)
        if not places:
            return BoxProbability(1.0, 0.0, "closed form", 1, d)
        if places != list(range(d)):
            centred_lo = [centred_lo[i] for i in places]
            centred_hi = [centred_hi[i] for i in places]
            chol = _cholesky([[covariance[a][b] for b in places] for a in places])
    if len(chol) == 1:
        s = chol[0][0]
        value = _interval_mass(centred_lo[0] / s, centred_hi[0] / s)
        return BoxProbability(value, 0.0, "closed form", 1, d)
    levels = len(chol) - 1
    fit = int(max_evaluations ** (1.0 / levels) + 1e-9)
    nodes = min(order, fit)
    if nodes >= 10:
        value = _tensor(chol, centred_lo, centred_hi, nodes, wide)
        coarse = max(4, round(0.75 * nodes))
        other = _tensor(chol, centred_lo, centred_hi, coarse, wide)
        count = nodes**levels + coarse**levels
        error = abs(value - other)
        if arrange:
            error += _outside_window(chol, centred_lo, centred_hi, nodes, wide)
        return BoxProbability(value, error, "tensor", count, d)
    value, error = _lattice(
        chol, centred_lo, centred_hi, lattice_points, lattice_copies
    )
    return BoxProbability(
        min(max(value, 0.0), 1.0),
        error,
        "lattice",
        lattice_points * lattice_copies,
        d,
    )


@_equation("EQ-MEAS-CONF-040")
@_scientific_method(
    "uncertis.normal_box_probability", operation="stats.distribution.box_probability"
)
def normal_box_probability(
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    order: int = 64,
    max_evaluations: int = 400_000,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> BoxProbability:
    """Return ``P(lower <= X <= upper)`` for ``X ~ N(mean, covariance)``.

    By the Cholesky factor ``C`` the event is ``a_i <= sum_{j<=i} c_ij z_j
    <= b_i`` for independent standard normal ``z``. Integrating level by level
    gives conditional limits ``a_i' = (a_i - sum_{j<i} c_ij z_j) / c_ii`` and
    ``P = int_{a_1'}^{b_1'} phi(z_1) int ... [Phi(b_d') - Phi(a_d')] dz``,
    exact in the last level (derived here, [EQ-MEAS-CONF-040]). When the
    nested rule with at most ``max_evaluations`` nodes still has at least
    ten nodes per level it is used, with the error estimated against a rule
    of three quarters of the nodes; otherwise the shifted lattice rule is
    used and its error is the standard error of the copies. A dimension one
    problem is a difference of two distribution functions.

    A coordinate without a limit is left out, which integrates it exactly,
    and the coordinates whose interval excludes the mean are integrated
    first, the deepest in its tail first. Each outer level of the tensor rule
    covers 7.5 standard deviations of its conditional law, or 7.5 beyond the
    limit nearer to its mean when the interval excludes that mean, so a
    rectangle far in a tail keeps its probability. A wide interval that is
    integrated before a correlated coordinate can still lose the mass that
    goes with values beyond its window; the mass outside the windows is
    bounded level by level and the bound is part of ``error_estimate`` of the
    tensor rule, at most ``6.4e-14`` per outer level. The bound takes the
    inner probability as one, so for a probability far below it the error
    estimate is not a relative accuracy.

    Args:
        mean: Mean vector.
        covariance: Symmetric positive definite covariance.
        lower: Lower limits (may be ``-inf``).
        upper: Upper limits (may be ``inf``), above ``lower`` in each
            coordinate.
        order: Largest number of nodes per level of the tensor rule (at
            least 4).
        max_evaluations: Largest number of nodes of the tensor rule.
        lattice_points: Points per copy of the lattice rule, 4093 or 16381
            (the sizes with a stored generator).
        lattice_copies: Number of shifted copies, at least 2.

    Returns:
        The probability, its error estimate and the rule used; ``dimension``
        is that of the vector, and the number of evaluations that of the
        coordinates with a limit.

    Raises:
        ValueError: If the sizes disagree, a limit pair is reversed or not
            a number, the covariance is not positive definite, or a rule
            parameter is out of range.

    References:
        [EQ-MEAS-CONF-040].

    """
    return _box_probability(
        mean,
        covariance,
        lower,
        upper,
        order=order,
        max_evaluations=max_evaluations,
        lattice_points=lattice_points,
        lattice_copies=lattice_copies,
        wide=True,
        arrange=True,
    )


@_equation("EQ-MEAS-CONF-040")
def _matrix(
    value: Sequence[Sequence[float]], k: int, name: str
) -> tuple[tuple[float, ...], ...]:
    """Return a validated correlation matrix as a tuple of tuples.

    Args:
        value: Candidate matrix.
        k: Required size.
        name: Name for error messages.

    Returns:
        The matrix with unit diagonal and symmetric entries in ``(-1, 1)``.

    Raises:
        ValueError: If the shape, diagonal, symmetry or range is wrong or the
            matrix is not positive definite.

    References:
        [EQ-MEAS-CONF-040]. No mathematical equation is evaluated.

    """
    if len(value) != k or any(len(row) != k for row in value):
        raise ValueError(f"{name} must be a {k} x {k} matrix")
    out = tuple(tuple(require_finite_real(v, name=name) for v in row) for row in value)
    for i in range(k):
        if out[i][i] != 1.0:
            raise ValueError(f"{name} must have a unit diagonal")
        for j in range(i):
            if out[i][j] != out[j][i]:
                raise ValueError(f"{name} must be symmetric")
            if not -1.0 < out[i][j] < 1.0:
                raise ValueError(f"{name} entries must lie in (-1, 1)")
    _cholesky(out)
    return out


@dataclass(frozen=True)
class LotModel:
    """A lot of items with correlated true values and correlated errors.

    The true values are ``q ~ N(process_mean, Sigma_q)`` and the readings
    ``y = q + e`` with ``e ~ N(0, Sigma_e)`` independent of ``q``, where
    ``Sigma_q`` and ``Sigma_e`` follow from the standard deviations and the
    correlation matrices (derived here, [EQ-MEAS-CONF-040]).

    Args:
        process_mean: Means of the true values, one per item.
        process_sd: Positive standard deviations of the true values.
        process_correlation: Correlation matrix of the true values.
        error_sd: Positive standard deviations of the errors.
        error_correlation: Correlation matrix of the errors, for example from
            a shared calibration.

    Raises:
        ValueError: If a size disagrees, a standard deviation is not positive
            or a correlation matrix is not a positive definite correlation
            matrix with entries in ``(-1, 1)``.

    References:
        [EQ-MEAS-CONF-040].

    """

    process_mean: tuple[float, ...]
    process_sd: tuple[float, ...]
    process_correlation: tuple[tuple[float, ...], ...]
    error_sd: tuple[float, ...]
    error_correlation: tuple[tuple[float, ...], ...]

    @_equation("EQ-MEAS-CONF-040")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a size, a standard deviation or a correlation
                matrix is invalid.

        References:
            [EQ-MEAS-CONF-040]. No mathematical equation is evaluated.

        """
        k = len(self.process_mean)
        if k < 1 or len(self.process_sd) != k or len(self.error_sd) != k:
            raise ValueError("the per-item vectors must have one size, at least 1")
        for v in (*self.process_mean, *self.process_sd, *self.error_sd):
            require_finite_real(v, name="model value")
        if min(*self.process_sd, *self.error_sd) <= 0.0:
            raise ValueError("the standard deviations must be positive")
        _matrix(self.process_correlation, k, "process_correlation")
        _matrix(self.error_correlation, k, "error_correlation")

    @property
    @_equation("EQ-MEAS-CONF-040")
    def size(self) -> int:
        """Return the number of items ``k``.

        References:
            [EQ-MEAS-CONF-040]. No mathematical equation is evaluated.

        """
        return len(self.process_mean)

    @classmethod
    @_equation("EQ-MEAS-CONF-040")
    def exchangeable(
        cls,
        items: int,
        *,
        process_mean: float,
        process_sd: float,
        process_correlation: float,
        error_sd: float,
        error_correlation: float,
    ) -> LotModel:
        """Return a lot of identical items with one common correlation each.

        Args:
            items: Number of items.
            process_mean: Common mean of the true values.
            process_sd: Common standard deviation of the true values.
            process_correlation: Common correlation of the true values.
            error_sd: Common standard deviation of the errors.
            error_correlation: Common correlation of the errors.

        Returns:
            The model with ``rho`` off the diagonal in both matrices.

        Raises:
            ValueError: If the common correlation is below ``-1 / (items -
                1)`` or the values are out of range.

        References:
            [EQ-MEAS-CONF-040]. No mathematical equation is evaluated.

        """

        def matrix(rho: float) -> tuple[tuple[float, ...], ...]:
            """Return the exchangeable correlation matrix.

            References:
                [EQ-MEAS-CONF-040]. No mathematical equation is evaluated.

            """
            return tuple(
                tuple(1.0 if i == j else rho for j in range(items))
                for i in range(items)
            )

        return cls(
            (process_mean,) * items,
            (process_sd,) * items,
            matrix(process_correlation),
            (error_sd,) * items,
            matrix(error_correlation),
        )

    @_equation("EQ-MEAS-CONF-040")
    def covariances(
        self, indices: Sequence[int] | None = None
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Return ``(Sigma_q, Sigma_e)`` for the items in ``indices``.

        Args:
            indices: Items to keep, in order; all items when ``None``.

        Returns:
            The two covariance matrices as nested lists.

        References:
            [EQ-MEAS-CONF-040]. No mathematical equation is evaluated beyond
            ``Sigma_ij = rho_ij s_i s_j``.

        """
        idx = list(range(self.size)) if indices is None else list(indices)
        sq = [
            [
                self.process_correlation[i][j] * self.process_sd[i] * self.process_sd[j]
                for j in idx
            ]
            for i in idx
        ]
        se = [
            [
                self.error_correlation[i][j] * self.error_sd[i] * self.error_sd[j]
                for j in idx
            ]
            for i in idx
        ]
        return sq, se


@dataclass(frozen=True)
class LotGlobalRisks:
    """Global risks of accepting a lot only when every reading is accepted.

    Args:
        consumer_risk: ``P(accept lot and not all items conform)``.
        producer_risk: ``P(reject lot and all items conform)``.
        probability_accept: ``P(every reading in its acceptance interval)``.
        probability_all_conforming: ``P(every true value conforms)``.
        accept_and_all_conforming: ``P(accept lot and all conform)``.
        conditional_consumer_risk: ``consumer_risk / probability_accept``
            (``nan`` when the lot is never accepted).
        error_estimate: Estimated absolute error of the two risks together.
            For a block of one item it is the error estimate of the
            quadrature of each risk plus a rounding allowance; for a block of
            several items it is the sum of the error estimates of the
            rectangle probabilities involved and, for a risk that is a
            difference of two of them, of the mass that the windows of the
            nested rule may omit (``6.4e-14`` per outer level); a heuristic
            and not a bound.
        methods: The rule used for each independent block, in block order.
        blocks: Item indices of each independent block.

    References:
        [EQ-MEAS-CONF-041].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_all_conforming: float
    accept_and_all_conforming: float
    conditional_consumer_risk: float
    error_estimate: float
    methods: tuple[str, ...]
    blocks: tuple[tuple[int, ...], ...]


@_equation("EQ-MEAS-CONF-041")
def _blocks(model: LotModel) -> list[list[int]]:
    """Return the independent blocks of items.

    Args:
        model: The lot model.

    Returns:
        Groups of item indices; items are joined when their process or error
        correlation is non-zero, directly or through other items.

    References:
        [EQ-MEAS-CONF-041]. No mathematical equation is evaluated.

    """
    k = model.size
    parent = list(range(k))

    def find(i: int) -> int:
        """Return the root of ``i`` with path halving.

        References:
            [EQ-MEAS-CONF-041]. No mathematical equation is evaluated.

        """
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(k):
        for j in range(i):
            if model.process_correlation[i][j] != 0.0 or (
                model.error_correlation[i][j] != 0.0
            ):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values())


@_equation("EQ-MEAS-CONF-041")
def _limit_vector(
    value: float | Sequence[float] | None, k: int, default: float
) -> list[float]:
    """Return a per-item limit vector from a scalar, a sequence or ``None``.

    Args:
        value: One limit for all items, one per item, or ``None``.
        k: Number of items.
        default: Limit used for ``None``.

    Returns:
        The ``k`` limits.

    Raises:
        ValueError: If a sequence has the wrong length.

    References:
        [EQ-MEAS-CONF-041]. No mathematical equation is evaluated.

    """
    if value is None:
        return [default] * k
    if isinstance(value, (int, float)):
        return [float(value)] * k
    if len(value) != k:
        raise ValueError("a limit sequence needs one value per item")
    return [float(v) for v in value]


_CANCELLATION = 1e-4
"""Largest ratio of a block risk to its minuend recomputed from disjoint regions.

A difference of two rectangle probabilities carries the mass that the windows
of the nested rule omit, up to ``1.3e-13`` in a pair, so a risk of ``1e-8``
keeps five digits. The sum of the probabilities of the disjoint regions has
no subtraction, but its nested rule has to resolve the step of the acceptance
probability at the limit, which costs digits when the error of the reading is
small against the process and the items are correlated. Below this ratio both
are computed and the one with the smaller stated error is returned; a
difference that is not above its own stated error is treated in the same way,
whatever its ratio.
"""
_WINDOW_LOSS = 6.4e-14
"""Largest mass that one outer level of the nested rule leaves outside its window.

An outer level integrates a standard normal variable over at most 7.5 standard
deviations beyond zero, so it omits up to ``2 Phi(-7.5) = 6.4e-14`` of the
probability [EQ-MEAS-CONF-040]. The comparison of two orders does not see the
omission, which is therefore added to the error of a difference.
"""
_TAIL_WINDOW_LOSS = 6.2e-13
"""Largest fraction of its mass that an outer level in a tail leaves outside its window.

An interval beyond zero with the nearer limit ``a`` is cut at
``sqrt(a^2 + 7.5^2)``, which omits the fraction
``Q(sqrt(a^2 + 56.25)) / Q(a) <= exp(-28.125) = 6.1e-13`` of the level, with
``Q`` the upper tail of the standard normal law; an interval across zero omits
less (``2 Phi(-7.5)`` of at least a half). The comparison of two orders does
not see it, so the probability of a region in a tail carries this fraction per
outer level in its error [EQ-MEAS-CONF-040].
"""
_EPS = 2.220446049250313e-16


@_equation("EQ-MEAS-CONF-040")
def _window_loss(*parts: BoxProbability) -> float:
    """Return the mass that the windows of the nested rule may have omitted.

    Args:
        parts: Rectangle probabilities that enter one difference.

    Returns:
        ``6.4e-14`` for each outer level of each probability computed by the
        nested rule; nothing for a closed form or for the lattice rule, which
        maps the whole range of each variable.

    References:
        [EQ-MEAS-CONF-040].

    """
    levels = sum(p.dimension - 1 for p in parts if p.method == "tensor")
    return _WINDOW_LOSS * levels


@_equation("EQ-MEAS-CONF-041")
def _product_error(values: Sequence[float], errors: Sequence[float]) -> float:
    """Return the first-order error of a product of uncertain factors.

    Args:
        values: The factors.
        errors: Absolute error estimates of the factors.

    Returns:
        ``sum_i e_i prod_{j != i} x_j`` formed without a division.

    References:
        [EQ-MEAS-CONF-041]. No mathematical equation of the registry is
        evaluated beyond the product rule of the first-order error.

    """
    n = len(values)
    prefix = [1.0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] * values[i]
    suffix = 1.0
    total = 0.0
    for i in range(n - 1, -1, -1):
        total += errors[i] * prefix[i] * suffix
        suffix *= values[i]
    return total


@_equation("EQ-MEAS-CONF-040")
@_equation("EQ-MEAS-CONF-041")
def _block_parts(
    model: LotModel,
    idx: Sequence[int],
    lo: Sequence[float],
    hi: Sequence[float],
    alo: Sequence[float],
    ahi: Sequence[float],
    options: dict[str, int],
) -> tuple[tuple[float, ...], tuple[float, ...], str]:
    """Return the probabilities and risks of one independent block.

    A block of one item is the single-item problem of
    :func:`uncertis.engineering.risk.global_conformity_risks`: the acceptance
    and conformance probabilities are closed forms and the accepted-and-
    conforming probability, the consumer's risk and the producer's risk are
    integrals of positive integrands. A larger block uses the rectangle
    probabilities of :func:`normal_box_probability`; its risks are the
    differences ``P(accept) - P(accept and conform)`` and
    ``P(conform) - P(accept and conform)``. When such a difference is below
    a ten-thousandth of its minuend or not above its own stated error (three
    or more items leave the nested rule few nodes per level), the sum of
    probabilities of disjoint regions (the first item whose true value, or
    reading, leaves its interval, on one side), all of positive terms, is
    computed as well [EQ-MEAS-CONF-041]; it replaces the difference when its
    stated error is the smaller of the two or the difference does not exceed
    its own error.
    The error of a difference includes the mass that the windows of the
    nested rule may omit (:func:`_window_loss`).

    Args:
        model: The lot model.
        idx: Item indices of the block.
        lo: Lower tolerance limits of all items.
        hi: Upper tolerance limits.
        alo: Lower acceptance limits.
        ahi: Upper acceptance limits.
        options: Keyword options of :func:`normal_box_probability`.

    Returns:
        The values ``(P(accept), P(conform), P(accept and conform), consumer,
        producer)``, their error estimates in the same order, and the name of
        the rule.

    Raises:
        ValueError: If an integral of the single-item problem cannot be
            resolved.

    References:
        [EQ-MEAS-CONF-041], [EQ-MEAS-CONF-040].

    """
    m = len(idx)
    t_lo, t_hi = [lo[i] for i in idx], [hi[i] for i in idx]
    a_lo, a_hi = [alo[i] for i in idx], [ahi[i] for i in idx]
    mu = [model.process_mean[i] for i in idx]
    if m == 1:
        i = idx[0]
        sp, um = model.process_sd[i], model.error_sd[i]
        spread = math.hypot(sp, um)
        plain = _direct_global_risks(mu[0], sp, um, lo[i], hi[i], alo[i], ahi[i])
        small = min(plain.consumer_risk, plain.producer_risk) < _DIRECT_FLOOR
        if small:
            risk_c, risk_p, both, e_c, e_p, e_j = _global_risk_parts(
                mu[0], sp, um, lo[i], hi[i], alo[i], ahi[i], with_joint=True
            )

        def mass(left: float, right: float, centre: float, sd: float) -> float:
            """Return the normal probability of ``[left, right]``.

            References:
                [EQ-MEAS-CONF-041].

            """
            return math.exp(
                log_normal_interval_mass(
                    -math.inf if math.isinf(left) else (left - centre) / sd,
                    math.inf if math.isinf(right) else (right - centre) / sd,
                )
            )

        accept = mass(alo[i], ahi[i], mu[0], spread)
        conform = mass(lo[i], hi[i], mu[0], sp)
        if not small:
            # both risks are well above the tolerance of the plain integrals
            risk_c, risk_p = plain.consumer_risk, plain.producer_risk
            both = accept - risk_c
            e_c, e_p, e_j = 1e-9 * risk_c, 1e-9 * risk_p, 1e-9 * risk_c
        floor = 4.0 * _EPS
        values = (accept, conform, both, risk_c, risk_p)
        errors = (floor * accept, floor * conform, e_j, e_c, e_p)
        return values, errors, "adaptive"
    sq, se = model.covariances(idx)
    sy = [[sq[i][j] + se[i][j] for j in range(m)] for i in range(m)]
    acc = _box_probability(mu, sy, a_lo, a_hi, wide=True, arrange=False, **options)
    conf = _box_probability(mu, sq, t_lo, t_hi, wide=True, arrange=False, **options)
    # vector (q_1, y_1, q_2, y_2, ...): cov(q_i, q_j) = Sq, cov(q_i, y_j) = Sq,
    # cov(y_i, y_j) = Sq + Se
    cov = [[0.0] * (2 * m) for _ in range(2 * m)]
    for i in range(m):
        for j in range(m):
            cov[2 * i][2 * j] = sq[i][j]
            cov[2 * i][2 * j + 1] = sq[i][j]
            cov[2 * i + 1][2 * j] = sq[i][j]
            cov[2 * i + 1][2 * j + 1] = sy[i][j]
    joint_mean = [v for x in mu for v in (x, x)]
    joint_lo = [v for i in range(m) for v in (t_lo[i], a_lo[i])]
    joint_hi = [v for i in range(m) for v in (t_hi[i], a_hi[i])]
    joint = _box_probability(
        joint_mean, cov, joint_lo, joint_hi, wide=True, arrange=False, **options
    )
    consumer = acc.value - joint.value
    e_c = acc.error_estimate + joint.error_estimate + _window_loss(acc, joint)
    if consumer < _CANCELLATION * acc.value or consumer <= e_c:
        pieces, e_pieces = _leaving_risk(
            joint_mean, cov, t_lo, t_hi, a_lo, a_hi, True, options
        )
        if e_pieces <= e_c or consumer <= e_c:
            consumer, e_c = pieces, e_pieces
    producer = conf.value - joint.value
    e_p = conf.error_estimate + joint.error_estimate + _window_loss(conf, joint)
    if producer < _CANCELLATION * conf.value or producer <= e_p:
        pieces, e_pieces = _leaving_risk(
            joint_mean, cov, t_lo, t_hi, a_lo, a_hi, False, options
        )
        if e_pieces <= e_p or producer <= e_p:
            producer, e_p = pieces, e_pieces
    values = (acc.value, conf.value, joint.value, consumer, producer)
    errors = (
        acc.error_estimate,
        conf.error_estimate,
        joint.error_estimate,
        e_c,
        e_p,
    )
    return values, errors, joint.method


@_equation("EQ-MEAS-CONF-040")
@_equation("EQ-MEAS-CONF-041")
def _leaving_risk(
    joint_mean: Sequence[float],
    cov: Sequence[Sequence[float]],
    t_lo: Sequence[float],
    t_hi: Sequence[float],
    a_lo: Sequence[float],
    a_hi: Sequence[float],
    consumer: bool,
    options: dict[str, int],
) -> tuple[float, float]:
    """Return a block risk as a sum of disjoint rectangle probabilities.

    The consumer's risk is the probability that every reading is accepted and
    some true value is out of tolerance. The event is split by the first item
    whose true value leaves its interval, and by the side on which it leaves:
    items before it are in tolerance, items after it are unrestricted. The
    pieces are disjoint rectangles of the ``2m`` vector ``(q_1, y_1, ...)``,
    so no probability is subtracted. The producer's risk is the same with the
    roles of the true values and the readings exchanged [EQ-MEAS-CONF-041].

    The rectangle rule integrates its coordinates in the order given, each
    level over a window of 7.5 standard deviations of its conditional law.
    In each piece the item that leaves its interval comes first: behind a
    correlated item whose interval reaches beyond 7.5 standard deviations,
    the mass that goes with a value in the tail lies outside the window of
    that item's level (a correlation of 0.5 and limits at 9 lose ``1.5e-4``
    of the risk). Within the item the coordinate that leaves comes before
    its partner: for the producer's risk the reading is placed before the
    true value, because a true value in tolerance with a reading beyond the
    limit lies within a few measurement standard deviations of that limit, a
    part of the tolerance interval that a rule over the whole interval does
    not sample. A coordinate without a limit (the true value, or the
    reading, of an item after the one that leaves) is left out of the
    vector, which integrates it exactly and leaves the rule more nodes for
    the others.

    Args:
        joint_mean: Mean of the interleaved vector ``(q_1, y_1, ...)``.
        cov: Its covariance.
        t_lo: Lower tolerance limits of the block.
        t_hi: Upper tolerance limits.
        a_lo: Lower acceptance limits.
        a_hi: Upper acceptance limits.
        consumer: ``True`` for the consumer's risk, ``False`` for the
            producer's.
        options: Keyword options of :func:`normal_box_probability`.

    Returns:
        The risk and the sum of the error estimates of the pieces, each
        with the fraction of the piece that the windows of the nested rule may
        omit (``6.2e-13`` per outer level).

    References:
        [EQ-MEAS-CONF-041], [EQ-MEAS-CONF-040].

    """
    m = len(t_lo)
    inner_lo, inner_hi = (t_lo, t_hi) if consumer else (a_lo, a_hi)
    value = error = 0.0
    for i in range(m):
        for side in (-1, 1):
            edge = inner_lo[i] if side < 0 else inner_hi[i]
            if math.isinf(edge):
                continue
            # coordinates of items before ``i`` stay inside, those after are free
            lower: list[float] = []
            upper: list[float] = []
            for j in range(m):
                moving = [-math.inf, math.inf]
                if j < i:
                    moving = [inner_lo[j], inner_hi[j]]
                elif j == i:
                    moving = [-math.inf, edge] if side < 0 else [edge, math.inf]
                fixed = (a_lo[j], a_hi[j]) if consumer else (t_lo[j], t_hi[j])
                if consumer:
                    lower.extend((moving[0], fixed[0]))
                    upper.extend((moving[1], fixed[1]))
                else:
                    lower.extend((fixed[0], moving[0]))
                    upper.extend((fixed[1], moving[1]))
            # the item that leaves comes first, so that the levels of the
            # other items are centred on what its tail value implies; within
            # it the coordinate that leaves is integrated before its partner:
            # given a reading beyond the limit the true value is confined
            # near the limit, whereas a rule over the whole tolerance
            # interval has no node there
            first = [2 * i, 2 * i + 1] if consumer else [2 * i + 1, 2 * i]
            order = first + [a for a in range(2 * m) if a not in first]
            # a coordinate without a limit is integrated exactly by its absence
            order = [a for a in order if lower[a] > -math.inf or upper[a] < math.inf]
            piece = _box_probability(
                [joint_mean[a] for a in order],
                [[cov[a][b] for b in order] for a in order],
                [lower[a] for a in order],
                [upper[a] for a in order],
                wide=True,
                arrange=False,
                **options,
            )
            value += piece.value
            error += piece.error_estimate
            if piece.method == "tensor":
                error += _TAIL_WINDOW_LOSS * (piece.dimension - 1) * piece.value
    return value, error


_PLAIN_FLOOR = 1e-5
"""Smallest risk for which the difference of two rectangle probabilities is kept.

The difference ``P(accept) - P(accept and conform)`` carries an absolute error
of about ``1e-13`` (the window of the outer levels and the rounding of the
probabilities), so the risk is recomputed without a subtraction below this
value.
"""

_PLAIN_RATIO = 0.1
"""Smallest ratio of an error's standard deviation to the process's for the plain rule.

The nested rule of :func:`normal_box_probability` has a fixed number of nodes
per level and cannot resolve the step of the acceptance probability of a
reading whose error is small against the process. Against the exact path on
480 risks of lots of one to four items, and against ``pair_global_risks`` on
120 risks of correlated pairs, the plain rule is within ``3.1e-9`` relative of
the risk for risks from ``1e-5`` upwards when every ratio is at least ``0.1``;
below ``0.05`` it is off by up to ``6e-7`` at ``1e-5`` and ``2e-4`` in all.
"""


@_equation("EQ-MEAS-CONF-041")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.3, Eq. (19) and (20)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (www.bipm.org). Earlier "
        "locator: Section 9.5.2."
    ),
)
def _plain_lot_risks(
    model: LotModel,
    lo: Sequence[float],
    hi: Sequence[float],
    alo: Sequence[float],
    ahi: Sequence[float],
    order: int,
    max_evaluations: int,
    lattice_points: int,
    lattice_copies: int,
) -> LotGlobalRisks:
    """Return the lot's risks as differences of rectangle probabilities.

    ``P(accept)``, ``P(conform)`` and ``P(accept and conform)`` are products,
    over the independent blocks, of the rectangle probabilities of
    :func:`normal_box_probability`, and the risks are
    ``P(accept) - P(accept and conform)`` and
    ``P(conform) - P(accept and conform)`` [EQ-MEAS-CONF-041]. This is fast
    and accurate for risks that are not small.

    Args:
        model: Process and error model.
        lo: Lower tolerance limit of each item.
        hi: Upper tolerance limit of each item.
        alo: Lower acceptance limit of each item.
        ahi: Upper acceptance limit of each item.
        order: Largest number of nodes per level of the tensor rule.
        max_evaluations: Largest number of nodes of the tensor rule.
        lattice_points: Points per copy of the lattice rule.
        lattice_copies: Number of shifted copies of the lattice rule.

    Returns:
        The risks, the probabilities, a heuristic error estimate (the
        estimates of the rectangle probabilities and the mass that the
        windows of the nested rule may omit, see :func:`_window_loss`) and
        the rules used.

    References:
        [EQ-MEAS-CONF-041], [REF-JCGM-106-2012, Section 9.5.3, Eq. (19) and (20)].

    """
    p_acc = p_conf = p_joint = 1.0
    window = 0.0
    parts: list[tuple[float, float, float, float, float, float]] = []
    methods: list[str] = []
    blocks = _blocks(model)
    options = {
        "order": order,
        "max_evaluations": max_evaluations,
        "lattice_points": lattice_points,
        "lattice_copies": lattice_copies,
    }
    for idx in blocks:
        m = len(idx)
        sq, se = model.covariances(idx)
        mu = [model.process_mean[i] for i in idx]
        sy = [[sq[i][j] + se[i][j] for j in range(m)] for i in range(m)]
        t_lo, t_hi = [lo[i] for i in idx], [hi[i] for i in idx]
        a_lo, a_hi = [alo[i] for i in idx], [ahi[i] for i in idx]
        acc = _box_probability(mu, sy, a_lo, a_hi, wide=False, arrange=False, **options)
        conf = _box_probability(
            mu, sq, t_lo, t_hi, wide=False, arrange=False, **options
        )
        # vector (q_1, y_1, q_2, y_2, ...): cov(q_i, q_j) = Sq, cov(q_i, y_j) = Sq,
        # cov(y_i, y_j) = Sq + Se
        cov = [[0.0] * (2 * m) for _ in range(2 * m)]
        for i in range(m):
            for j in range(m):
                cov[2 * i][2 * j] = sq[i][j]
                cov[2 * i][2 * j + 1] = sq[i][j]
                cov[2 * i + 1][2 * j] = sq[i][j]
                cov[2 * i + 1][2 * j + 1] = sy[i][j]
        joint_mean = [v for x in mu for v in (x, x)]
        joint_lo = [v for i in range(m) for v in (t_lo[i], a_lo[i])]
        joint_hi = [v for i in range(m) for v in (t_hi[i], a_hi[i])]
        joint = _box_probability(
            joint_mean, cov, joint_lo, joint_hi, wide=False, arrange=False, **options
        )
        parts.append(
            (
                acc.value,
                conf.value,
                joint.value,
                acc.error_estimate,
                conf.error_estimate,
                joint.error_estimate,
            )
        )
        methods.append(joint.method)
        p_acc *= acc.value
        p_conf *= conf.value
        p_joint *= joint.value
        # the windows of the nested rule: once for each of the two differences
        window += _window_loss(acc, joint) + _window_loss(conf, joint)
    error = window
    for b, part in enumerate(parts):
        others_acc = others_conf = others_joint = 1.0
        for c, other in enumerate(parts):
            if c != b:
                others_acc *= other[0]
                others_conf *= other[1]
                others_joint *= other[2]
        error += (
            part[3] * others_acc + part[4] * others_conf + 2.0 * part[5] * others_joint
        )
    consumer = p_acc - p_joint
    producer = p_conf - p_joint
    conditional = consumer / p_acc if p_acc > 0.0 else math.nan
    return LotGlobalRisks(
        consumer,
        producer,
        p_acc,
        p_conf,
        p_joint,
        conditional,
        error,
        tuple(methods),
        tuple(tuple(b) for b in blocks),
    )


@_equation("EQ-MEAS-CONF-041")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The source defines the global event risks; dependence among multiple "
        "lot items is a local extension."
    ),
)
@_scientific_method("uncertis.lot_global_risks", operation="uq.lot.acceptance_risks")
def lot_global_risks(
    model: LotModel,
    *,
    lower: float | Sequence[float] | None = None,
    upper: float | Sequence[float] | None = None,
    accept_lower: float | Sequence[float] | None = None,
    accept_upper: float | Sequence[float] | None = None,
    order: int = 64,
    max_evaluations: int = 400_000,
    lattice_points: int = 4093,
    lattice_copies: int = 8,
) -> LotGlobalRisks:
    """Return the lot's consumer's and producer's risks for ``k`` items.

    The lot is accepted when reading ``i`` lies in ``[A_L_i, A_U_i]`` for every
    item. With the rectangle probabilities of
    :func:`normal_box_probability`, ``P(accept)`` is that of ``y`` over the
    acceptance box, ``P(conform)`` that of ``q`` over the tolerance box and
    ``P(accept and conform)`` that of ``(q, y)`` over the product of the two,
    each as a product over the independent blocks of the model. The
    consumer's risk is ``P(accept) - P(accept and conform)`` and the
    producer's ``P(conform) - P(accept and conform)`` [EQ-MEAS-CONF-041].
    These differences are returned when both are at least ``1e-5`` and above
    the stated error of the result, and the standard deviation of every
    item's error is at least ``0.1`` of its process's (the range in which the
    nested rule is within ``3e-9`` relative of the risk on the measured
    table); below ``1e-13`` the subtraction loses every digit, a small error
    against the process is a step that the fixed nodes of the rule do not
    resolve, and a block of three or more items leaves the rule so few nodes
    per level that a difference can be smaller than its error. Outside that
    range each block
    yields its own risks as integrals over the event itself (see
    :func:`_block_parts`), and the lot risks are the sums
    ``sum_b (prod_{b' < b} P(A_b')) r_b (prod_{b' > b} P(A_b' and C_b'))`` of
    products of non-negative numbers, so every risk keeps a relative accuracy
    of about ``1e-10`` for independent items, however small it is.

    Args:
        model: Process and error model.
        lower: Lower tolerance limit, one for all items, one per item or
            ``None`` for none.
        upper: Upper tolerance limit, as ``lower``.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.
        order: Largest number of nodes per level of the tensor rule.
        max_evaluations: Largest number of nodes of the tensor rule.
        lattice_points: Points per copy of the lattice rule, 4093 or 16381
            (the sizes with a stored generator).
        lattice_copies: Number of shifted copies of the lattice rule.

    Returns:
        The risks, the underlying probabilities, an error estimate (the sum
        of the estimates for the two risks, relative to each risk about
        ``1e-10`` for independent items and a heuristic for blocks of
        several items) and the rules used (``"adaptive"`` for a single-item
        block, ``"tensor"`` or ``"lattice"`` otherwise).

    Raises:
        ValueError: If no tolerance limit is given, a limit pair is reversed,
            a sequence has the wrong length or the integral of a single-item
            risk cannot be resolved to a relative ``1e-9``.

    References:
        [EQ-MEAS-CONF-041], [REF-JCGM-106-2012, Section 9.5.2].

    """
    integer_at_least(order, "order", 4)
    integer_at_least(max_evaluations, "max_evaluations")
    integer_at_least(lattice_copies, "lattice_copies", 2)
    k = model.size
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = _limit_vector(lower, k, -math.inf)
    hi = _limit_vector(upper, k, math.inf)
    alo = lo if accept_lower is None else _limit_vector(accept_lower, k, -math.inf)
    ahi = hi if accept_upper is None else _limit_vector(accept_upper, k, math.inf)
    if any(not lo[i] < hi[i] or not alo[i] < ahi[i] for i in range(k)):
        raise ValueError("each lower limit must be below its upper limit")
    plain = _plain_lot_risks(
        model, lo, hi, alo, ahi, order, max_evaluations, lattice_points, lattice_copies
    )
    if (
        min(plain.consumer_risk, plain.producer_risk) >= _PLAIN_FLOOR
        and min(plain.consumer_risk, plain.producer_risk) > plain.error_estimate
        and min(model.error_sd[i] / model.process_sd[i] for i in range(k))
        >= _PLAIN_RATIO
    ):
        return plain
    blocks = _blocks(model)
    options = {
        "order": order,
        "max_evaluations": max_evaluations,
        "lattice_points": lattice_points,
        "lattice_copies": lattice_copies,
    }
    parts: list[tuple[float, ...]] = []
    part_errors: list[tuple[float, ...]] = []
    methods: list[str] = []
    known: dict[tuple[float, ...], tuple[tuple[float, ...], tuple[float, ...], str]]
    known = {}
    for idx in blocks:
        # identical single items (the usual lot) share one set of integrals
        key = (
            (
                model.process_mean[idx[0]],
                model.process_sd[idx[0]],
                model.error_sd[idx[0]],
                lo[idx[0]],
                hi[idx[0]],
                alo[idx[0]],
                ahi[idx[0]],
            )
            if len(idx) == 1
            else None
        )
        if key is not None and key in known:
            values, errors, method = known[key]
        else:
            values, errors, method = _block_parts(model, idx, lo, hi, alo, ahi, options)
            if key is not None:
                known[key] = (values, errors, method)
        parts.append(values)
        part_errors.append(errors)
        methods.append(method)
    p_acc = math.prod(p[0] for p in parts)
    p_conf = math.prod(p[1] for p in parts)
    p_joint = math.prod(p[2] for p in parts)
    # With the block probabilities a_b = P(A_b), c_b = P(C_b), j_b = P(A_b and
    # C_b) and the block risks r_b = P(A_b, not C_b) = a_b - j_b and
    # s_b = P(C_b, not A_b) = c_b - j_b, the identity
    # prod a - prod j = sum_b (prod_{b' < b} a_b') r_b (prod_{b' > b} j_b')
    # (and the same with c and s) writes both risks as sums of products of
    # non-negative numbers [EQ-MEAS-CONF-041].
    consumer = producer = error = 0.0
    for b, (part, errs) in enumerate(zip(parts, part_errors, strict=True)):
        before_a = [p[0] for p in parts[:b]]
        before_c = [p[1] for p in parts[:b]]
        after_j = [p[2] for p in parts[b + 1 :]]
        e_before_a = [e[0] for e in part_errors[:b]]
        e_before_c = [e[1] for e in part_errors[:b]]
        e_after_j = [e[2] for e in part_errors[b + 1 :]]
        consumer += math.prod(before_a) * part[3] * math.prod(after_j)
        producer += math.prod(before_c) * part[4] * math.prod(after_j)
        error += _product_error(
            [*before_a, part[3], *after_j], [*e_before_a, errs[3], *e_after_j]
        )
        error += _product_error(
            [*before_c, part[4], *after_j], [*e_before_c, errs[4], *e_after_j]
        )
    conditional = consumer / p_acc if p_acc > 0.0 else math.nan
    return LotGlobalRisks(
        consumer,
        producer,
        p_acc,
        p_conf,
        p_joint,
        conditional,
        error + 4.0 * _EPS * (consumer + producer),
        tuple(methods),
        tuple(tuple(b) for b in blocks),
    )
