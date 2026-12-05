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
:func:`uncertis.engineering.risk.pair_global_risks` [EQ-MEAS-CONF-041].

References:
    [EQ-MEAS-CONF-040], [EQ-MEAS-CONF-041], [REF-JCGM-106-2012,
    Sections 9.5.2 to 9.5.4].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis.core import require_finite_real
from uncertis.engineering.risk.conformity.nonnormal import _cholesky
from uncertis.engineering.risk.conformity.scalar import _legendre_rule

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
            nodes; for the lattice it is the standard error of the shifted
            copies. Neither is a guaranteed bound.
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


def _tensor(
    chol: list[list[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    nodes_per_level: int,
) -> float:
    """Return the box probability by nested Gauss-Legendre quadrature.

    Args:
        chol: Lower Cholesky factor of the covariance.
        lower: Lower limits of the centred vector.
        upper: Upper limits of the centred vector.
        nodes_per_level: Gauss-Legendre nodes per outer level.

    Returns:
        ``int phi(z_1) ... phi(z_{d-1}) [Phi(b_d) - Phi(a_d)] dz`` over the
        conditional limits, each truncated at 7.5 standard deviations, with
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
        a = max(a, -_TRUNCATION)
        b = min(b, _TRUNCATION)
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
    if order < 4 or max_evaluations < 1 or lattice_copies < 2:
        raise ValueError("rule parameters are out of range")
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
    if d == 1:
        s = chol[0][0]
        value = _interval_mass(centred_lo[0] / s, centred_hi[0] / s)
        return BoxProbability(value, 0.0, "closed form", 1, 1)
    levels = d - 1
    fit = int(max_evaluations ** (1.0 / levels) + 1e-9)
    nodes = min(order, fit)
    if nodes >= 10:
        value = _tensor(chol, centred_lo, centred_hi, nodes)
        coarse = max(4, round(0.75 * nodes))
        other = _tensor(chol, centred_lo, centred_hi, coarse)
        count = nodes**levels + coarse**levels
        return BoxProbability(value, abs(value - other), "tensor", count, d)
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
    def size(self) -> int:
        """Return the number of items ``k``.

        References:
            [EQ-MEAS-CONF-040]. No mathematical equation is evaluated.

        """
        return len(self.process_mean)

    @classmethod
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
        error_estimate: Estimated absolute error of the risks (the sum of the
            error estimates of the rectangle probabilities involved, each a
            heuristic and not a bound).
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
        The risks, the underlying probabilities, an error estimate and the
        rules used.

    Raises:
        ValueError: If no tolerance limit is given, a limit pair is reversed
            or a sequence has the wrong length.

    References:
        [EQ-MEAS-CONF-041], [REF-JCGM-106-2012, Section 9.5.2].

    """
    k = model.size
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = _limit_vector(lower, k, -math.inf)
    hi = _limit_vector(upper, k, math.inf)
    alo = lo if accept_lower is None else _limit_vector(accept_lower, k, -math.inf)
    ahi = hi if accept_upper is None else _limit_vector(accept_upper, k, math.inf)
    if any(not lo[i] < hi[i] or not alo[i] < ahi[i] for i in range(k)):
        raise ValueError("each lower limit must be below its upper limit")
    p_acc = p_conf = p_joint = 1.0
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
        acc = normal_box_probability(mu, sy, a_lo, a_hi, **options)
        conf = normal_box_probability(mu, sq, t_lo, t_hi, **options)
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
        joint = normal_box_probability(joint_mean, cov, joint_lo, joint_hi, **options)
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
    error = 0.0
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
