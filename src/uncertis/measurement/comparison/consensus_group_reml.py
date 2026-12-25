"""Consensus value with an estimated within-group correlation.

The model of :mod:`uncertis.measurement.comparison.consensus_correlated` takes the
correlation ``rho`` of the laboratory effects inside a group (laboratories
that share a reference, an apparatus or a team) as known. Here ``rho`` and the
between-laboratory variance ``tau^2`` are estimated from the results by
restricted maximum likelihood (REML), with ``x ~ N(mu 1, Sigma)`` and
``Sigma = tau^2 C(rho) + diag(u^2)`` for stated standard uncertainties ``u``
[EQ-MEAS-MSA-050].

The covariance is block diagonal with one block per group. Writing
``d = tau^2 (1 - rho)`` and ``c = tau^2 rho``, a block is ``A + c 1 1'`` with
``A = diag(u_i^2 + d)``, so the determinant, the inverse and the restricted
likelihood follow from the Sherman-Morrison identity in ``O(n)``; no matrix is
formed. The consensus value and its standard uncertainty are the
generalized-least-squares values of
:func:`uncertis.measurement.correlated_consensus` at the estimated pair
[EQ-MEAS-MSA-051].

The standard uncertainty is conditional on the estimated ``(tau^2, rho)``;
it does not carry their estimation error, which is large for a few groups
(see the coverage in [EQ-MEAS-MSA-051]).

References:
    [EQ-MEAS-MSA-033], [EQ-MEAS-MSA-050], [EQ-MEAS-MSA-051],
    [REF-PATTERSON-THOMPSON-1971].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import known_labels

__all__ = [
    "GroupCorrelationFit",
    "fit_group_correlation_consensus",
    "group_restricted_loglikelihood",
]

_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
_TAU_GRID = 17
_RHO_GRID = 9
_TOL = 1e-9


@dataclass(frozen=True)
class _Data:
    """Results arranged by group with the stated variances.

    Attributes:
        x: Results minus their mean.
        shift: The mean that was removed.
        u2: Squared stated standard uncertainties.
        members: Indices of the laboratories of each group.

    References:
        [EQ-MEAS-MSA-050]. No mathematical equation is evaluated.

    """

    x: tuple[float, ...]
    shift: float
    u2: tuple[float, ...]
    members: tuple[tuple[int, ...], ...]


@_equation("EQ-MEAS-MSA-050")
def _arrange(
    x: Sequence[float], u: Sequence[float], groups: Sequence[Hashable]
) -> _Data:
    """Validate the inputs and arrange them by group.

    Args:
        x: Reported values.
        u: Stated standard uncertainties, positive.
        groups: Group label of each laboratory.

    Returns:
        The arranged data.

    Raises:
        ValueError: If the lengths differ, fewer than two results are given
            or an uncertainty is not positive.

    References:
        [EQ-MEAS-MSA-050]. No mathematical equation is evaluated.

    """
    known_labels(groups, "groups")
    n = len(x)
    if n < 2 or len(u) != n or len(groups) != n:
        raise ValueError(
            "at least two results with one uncertainty and one group label each "
            "are required"
        )
    xs = [require_finite_real(v, name="x") for v in x]
    us = [require_finite_real(v, name="u") for v in u]
    if any(not v > 0.0 for v in us):
        raise ValueError("stated standard uncertainties must be positive")
    order: dict[Hashable, list[int]] = {}
    for i, g in enumerate(groups):
        order.setdefault(g, []).append(i)
    shift = math.fsum(xs) / n
    return _Data(
        tuple(v - shift for v in xs),
        shift,
        tuple(v * v for v in us),
        tuple(tuple(m) for m in order.values()),
    )


@_equation("EQ-MEAS-MSA-050")
def _rho_lower(data: _Data) -> float:
    """Return the smallest correlation for which ``C(rho)`` is semidefinite.

    Args:
        data: Arranged data.

    Returns:
        ``-1 / (m - 1)`` for the largest group size ``m``.

    Raises:
        ValueError: If no group has two laboratories.

    Equation:
        [EQ-MEAS-MSA-050].

    References:
        [EQ-MEAS-MSA-050].

    """
    m = max(len(g) for g in data.members)
    if m < 2:
        raise ValueError("a within-group correlation needs a group of two or more")
    return -1.0 / (m - 1)


@_equation("EQ-MEAS-MSA-050")
def _blocks(
    data: _Data, tau2: float, rho: float
) -> tuple[float, float, float, float, list[tuple[float, float, float]]]:
    """Return the Sherman-Morrison sums of the restricted likelihood.

    Args:
        data: Arranged data.
        tau2: Between-laboratory variance.
        rho: Within-group correlation.

    Returns:
        ``(log|Sigma|, P, B, x' Sigma^-1 x, per-group (S, T, f))`` with
        ``P = 1' Sigma^-1 1`` and ``B = 1' Sigma^-1 x``.

    Equation:
        [EQ-MEAS-MSA-050].

    References:
        [EQ-MEAS-MSA-050].

    """
    d = tau2 * (1.0 - rho)
    c = tau2 * rho
    logdet = 0.0
    p = 0.0
    b = 0.0
    quad = 0.0
    parts: list[tuple[float, float, float]] = []
    for grp in data.members:
        s = t = q = 0.0
        for i in grp:
            a = data.u2[i] + d
            logdet += math.log(a)
            s += 1.0 / a
            t += data.x[i] / a
            q += data.x[i] * data.x[i] / a
        f = 1.0 + c * s
        logdet += math.log(f)
        p += s / f
        b += t / f
        quad += q - c * t * t / f
        parts.append((s, t, f))
    return logdet, p, b, quad, parts


@_equation("EQ-MEAS-MSA-050")
def _loglik(data: _Data, tau2: float, rho: float) -> float:
    """Return the restricted log-likelihood without its additive constant.

    Args:
        data: Arranged data.
        tau2: Between-laboratory variance.
        rho: Within-group correlation.

    Returns:
        ``-(log|Sigma| + log P + r' Sigma^-1 r) / 2`` with the generalized
        least-squares residual ``r``.

    Equation:
        [EQ-MEAS-MSA-050].

    References:
        [EQ-MEAS-MSA-050].

    """
    logdet, p, b, quad, _ = _blocks(data, tau2, rho)
    return -0.5 * (logdet + math.log(p) + quad - b * b / p)


@_equation("EQ-MEAS-MSA-050")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.group_restricted_loglikelihood",
    operation="stats.inference.random_effects_loglikelihood",
)
def group_restricted_loglikelihood(
    x: Sequence[float],
    u: Sequence[float],
    groups: Sequence[Hashable],
    tau2: float,
    rho: float,
) -> float:
    """Return the restricted log-likelihood of ``(tau^2, rho)``.

    ``l_R = -1/2 [log|Sigma| + log(1' Sigma^-1 1) + r' Sigma^-1 r]`` with
    ``r = x - mu_hat 1``, computed block by block from the Sherman-Morrison
    identity. The constant ``-(n - 1)/2 log(2 pi) + 1/2 log n`` of the
    likelihood of ``n - 1`` orthonormal contrasts is left out; it does not
    depend on the parameters (derived here).

    Args:
        x: Reported values.
        u: Stated standard uncertainties, positive.
        groups: Group label of each laboratory.
        tau2: Between-laboratory variance, non-negative.
        rho: Within-group correlation, from ``-1 / (m - 1)`` (``m`` the
            largest group) to 1.

    Returns:
        The restricted log-likelihood without the constant.

    Raises:
        ValueError: If the inputs are invalid or ``rho`` is out of range.

    Equation:
        [EQ-MEAS-MSA-050].

    References:
        [REF-PATTERSON-THOMPSON-1971] (not read for this record).

    """
    data = _arrange(x, u, groups)
    t = require_finite_real(tau2, name="tau2")
    r = require_finite_real(rho, name="rho")
    if t < 0.0:
        raise ValueError("tau2 must be non-negative")
    if not _rho_lower(data) <= r <= 1.0:
        raise ValueError("rho is outside the range for which C(rho) is semidefinite")
    return _loglik(data, t, r)


@_equation("EQ-MEAS-MSA-050")
def _golden_max(
    f: Callable[[float], float], lo: float, hi: float
) -> tuple[float, float]:
    """Maximize a unimodal function on a bracket by golden-section search.

    Args:
        f: Function to maximize.
        lo: Lower end of the bracket.
        hi: Upper end of the bracket.

    Returns:
        ``(argmax, f(argmax))``.

    References:
        [EQ-MEAS-MSA-050]. No mathematical equation is evaluated.

    """
    a, b = lo, hi
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc, fd = f(c), f(d)
    width = b - a
    while b - a > _TOL * max(width, 1e-300):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = f(d)
    x = 0.5 * (a + b)
    return x, f(x)


@_equation("EQ-MEAS-MSA-050")
def _best_tau2(data: _Data, rho: float, grid: Sequence[float]) -> tuple[float, float]:
    """Maximize the restricted log-likelihood over ``tau^2`` at fixed ``rho``.

    Args:
        data: Arranged data.
        rho: Within-group correlation.
        grid: Ascending grid of ``tau^2`` starting at 0.

    Returns:
        ``(tau^2, log-likelihood)``; at ``tau^2 = 0`` the value does not
        depend on ``rho``.

    Equation:
        [EQ-MEAS-MSA-050].

    References:
        [EQ-MEAS-MSA-050].

    """
    values = [_loglik(data, t, rho) for t in grid]
    k = max(range(len(grid)), key=values.__getitem__)
    lo = grid[max(k - 1, 0)]
    hi = grid[min(k + 1, len(grid) - 1)]
    t, val = _golden_max(lambda s: _loglik(data, s, rho), lo, hi)
    if values[k] >= val:
        t, val = grid[k], values[k]
    if values[0] >= val - 1e-10:  # a gain below 1e-10 is not distinguishable from 0
        t, val = grid[0], values[0]
    return t, val


@_equation("EQ-MEAS-MSA-050")
def _best_rho(
    data: _Data, tau2: float | None, grid: Sequence[float], lo: float
) -> tuple[float, float, float]:
    """Maximize the restricted log-likelihood over ``rho`` (and ``tau^2``).

    Args:
        data: Arranged data.
        tau2: Fixed ``tau^2`` or ``None`` to profile it out.
        grid: Ascending grid of ``tau^2`` used when it is profiled.
        lo: Smallest admissible correlation.

    Returns:
        ``(rho, tau^2, log-likelihood)``.

    Equation:
        [EQ-MEAS-MSA-050].

    References:
        [EQ-MEAS-MSA-050].

    """

    def at(r: float) -> tuple[float, float]:
        """Return the best ``(tau^2, log-likelihood)`` at ``rho``.

        Args:
            r: Correlation.

        Returns:
            The maximizing ``tau^2`` and the value.

        References:
            [EQ-MEAS-MSA-050]. No mathematical equation is evaluated.

        """
        if tau2 is None:
            return _best_tau2(data, r, grid)
        return tau2, _loglik(data, tau2, r)

    rhos = [lo + (1.0 - lo) * i / (_RHO_GRID - 1) for i in range(_RHO_GRID)]
    values = [at(r)[1] for r in rhos]
    k = max(range(_RHO_GRID), key=values.__getitem__)
    a, b = rhos[max(k - 1, 0)], rhos[min(k + 1, _RHO_GRID - 1)]
    r, val = _golden_max(lambda s: at(s)[1], a, b)
    for cand, cv in ((rhos[k], values[k]), (lo, values[0]), (1.0, values[-1])):
        if cv > val:
            r, val = cand, cv
    t, val = at(r)
    return r, t, val


@dataclass(frozen=True)
class GroupCorrelationFit:
    """Consensus value with REML estimates of ``tau^2`` and the correlation.

    Attributes:
        tau2: Between-laboratory variance used.
        tau2_method: ``"REML"`` or ``"stated"``.
        rho: Within-group correlation used; ``nan`` when ``tau2 = 0`` leaves
            it undetermined.
        rho_method: ``"REML"`` or ``"stated"``.
        mu: Generalized-least-squares consensus at ``(tau2, rho)``.
        u_mu: ``1 / sqrt(1' Sigma^-1 1)``, conditional on ``(tau2, rho)``.
        weights: ``Sigma^-1 1 / (1' Sigma^-1 1)`` in the input order; they sum
            to one and may be negative.
        loglik: Restricted log-likelihood at ``(tau2, rho)`` without its
            additive constant.
        loglik_independent: Its maximum at ``rho = 0`` over ``tau^2``.
        lr_independent: ``2 (loglik - loglik_independent)``; the null
            distribution is not chi-square because ``rho = 0`` and
            ``tau^2 = 0`` lie on or near the boundary of the parameter space.
        rho_range: Smallest and largest admissible correlation.
        notes: Warnings that belong next to the result.

    References:
        [EQ-MEAS-MSA-050], [EQ-MEAS-MSA-051].

    """

    tau2: float
    tau2_method: str
    rho: float
    rho_method: str
    mu: float
    u_mu: float
    weights: tuple[float, ...]
    loglik: float
    loglik_independent: float
    lr_independent: float
    rho_range: tuple[float, float]
    notes: tuple[str, ...] = ()


@_equation("EQ-MEAS-MSA-050")
@_equation("EQ-MEAS-MSA-051")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_group_correlation_consensus",
    operation="measurement.comparison.consensus_value",
)
def fit_group_correlation_consensus(
    x: Sequence[float],
    u: Sequence[float],
    groups: Sequence[Hashable],
    *,
    tau2: float | None = None,
    rho: float | None = None,
) -> GroupCorrelationFit:
    """Return the consensus value with REML estimates of ``tau^2`` and ``rho``.

    ``x ~ N(mu 1, tau^2 C(rho) + diag(u^2))`` with ``C`` of unit diagonal and
    entry ``rho`` for two laboratories of one group. The restricted
    likelihood (derived here) is maximized over ``tau^2 >= 0`` and ``rho``
    in ``[-1/(m-1), 1]`` by a grid followed by nested golden-section
    searches; either parameter can be fixed. With both fixed the value
    equals :func:`uncertis.measurement.correlated_consensus`; with
    ``tau^2 = 0`` the correlation is undetermined and the independent
    weights result.

    Args:
        x: Reported values.
        u: Stated standard uncertainties, positive.
        groups: Group label of each laboratory.
        tau2: Fixed between-laboratory variance, or ``None`` to estimate.
        rho: Fixed within-group correlation, or ``None`` to estimate.

    Returns:
        The fit.

    Raises:
        ValueError: If the inputs are invalid, no group has two laboratories
            or a fixed value is out of range.

    Equation:
        [EQ-MEAS-MSA-050], [EQ-MEAS-MSA-051].

    References:
        [REF-PATTERSON-THOMPSON-1971] (not read for this record).

    """
    data = _arrange(x, u, groups)
    lo = _rho_lower(data)
    n = len(data.x)
    if tau2 is not None:
        tau2 = require_finite_real(tau2, name="tau2")
        if tau2 < 0.0:
            raise ValueError("tau2 must be non-negative")
    if rho is not None:
        rho = require_finite_real(rho, name="rho")
        if not lo <= rho <= 1.0:
            raise ValueError(
                "rho is outside the range for which C(rho) is semidefinite"
            )
    scale = max(
        math.fsum(v * v for v in data.x) / (n - 1), math.fsum(data.u2) / n, 1e-300
    )
    grid = [0.0] + [
        scale * 10.0 ** (-6.0 + 9.0 * i / (_TAU_GRID - 2)) for i in range(_TAU_GRID - 1)
    ]
    notes: list[str] = []
    if tau2 is not None and rho is not None:
        t, r, val = tau2, rho, _loglik(data, tau2, rho)
    elif rho is not None:
        t, val = _best_tau2(data, rho, grid)
        r = rho
    else:
        r, t, val = _best_rho(data, tau2, grid, lo)
    r_used = r
    if t == 0.0 and rho is None:
        r_used = math.nan
        if tau2 is None:
            notes.append("tau2 is estimated as 0: the correlation is undetermined")
    if rho is None and not math.isnan(r_used):
        if r_used >= 1.0 - 1e-6:
            notes.append(
                "rho is estimated at its upper bound 1: laboratories of a group "
                "share one effect"
            )
        elif r_used <= lo + 1e-6 * (1.0 - lo):
            notes.append("rho is estimated at its lower bound")
    r_eval = 0.0 if math.isnan(r_used) else r_used
    _, p, b, _, parts = _blocks(data, t, r_eval)
    d = t * (1.0 - r_eval)
    weights = [0.0] * n
    for grp, (_, _, f) in zip(data.members, parts, strict=True):
        for i in grp:
            weights[i] = 1.0 / ((data.u2[i] + d) * f * p)
    _, val0 = _best_tau2(data, 0.0, grid)
    return GroupCorrelationFit(
        tau2=t,
        tau2_method="stated" if tau2 is not None else "REML",
        rho=r_used,
        rho_method="stated" if rho is not None else "REML",
        mu=data.shift + b / p,
        u_mu=1.0 / math.sqrt(p),
        weights=tuple(weights),
        loglik=val,
        loglik_independent=val0,
        lr_independent=2.0 * (val - val0),
        rho_range=(lo, 1.0),
        notes=tuple(notes),
    )
