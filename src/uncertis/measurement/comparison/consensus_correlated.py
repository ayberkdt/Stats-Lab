"""Consensus value with correlated laboratory effects.

Laboratories that share a reference standard, an apparatus, a calibration service or a
team do not scatter independently around the common value. The model of
:mod:`uncertis.measurement.quality_control.interlaboratory` already accepts a
correlation matrix ``C`` of the laboratory effects,
``x ~ N(mu 1, tau^2 C + diag(u^2))``; this module states the covariance structure
explicitly (laboratories in groups, effects correlated by ``rho`` within a group),
returns the generalized-least-squares consensus with its weights, and puts beside it the
answer an analyst gets who ignores the correlation: the same point estimate formula with
independent weights, the standard uncertainty it would state, the standard deviation it
really has and the coverage of the interval built on the stated value [EQ-MEAS-MSA-033],
[EQ-MEAS-MSA-034].

At ``rho = 0`` the fit equals :func:`uncertis.measurement.consensus_value`.

References:
    [EQ-MEAS-MSA-033], [EQ-MEAS-MSA-034], [EQ-MEAS-ILC-001].

"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import finite_entries, known_labels, known_number
from uncertis.measurement.quality_control.interlaboratory import Method, consensus_value
from uncertis.numerics.linalg import solve_spd

__all__ = [
    "CorrelatedConsensus",
    "correlated_consensus",
    "group_effect_covariance",
]

_NORMAL = NormalDist()

Matrix = tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-ILC-001")
@_equation("EQ-MEAS-MSA-033")
@_scientific_method(
    "uncertis.group_effect_covariance",
    operation="measurement.comparison.grouped_effect_covariance",
)
def group_effect_covariance(
    groups: Sequence[Hashable], rho: float, tau2: float, u2: Sequence[float]
) -> Matrix:
    """Return ``Sigma = tau^2 C + diag(u^2)`` for grouped laboratories.

    ``C`` has a unit diagonal, entry ``rho`` for two different laboratories
    of the same group and 0 otherwise.

    Args:
        groups: Group label of each laboratory.
        rho: Correlation of the effects within a group, in ``(-1, 1)``.
        tau2: Between-laboratory variance.
        u2: Squared stated standard uncertainties.

    Returns:
        The covariance matrix of the results.

    Raises:
        ValueError: If the lengths differ, ``rho`` or ``tau2`` is out of
            range.

    Equation:
        [EQ-MEAS-MSA-033].

    References:
        [EQ-MEAS-ILC-001].

    """
    known_labels(groups, "groups")
    finite_entries(u2, "u2")
    if len(groups) != len(u2):
        raise ValueError("one group label per laboratory is required")
    r = require_finite_real(rho, name="rho")
    if not -1.0 < r < 1.0:
        raise ValueError("rho must lie in (-1, 1)")
    t = require_finite_real(tau2, name="tau2")
    if t < 0.0:
        raise ValueError("tau2 must be non-negative")
    n = len(groups)
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                value = t + u2[i]
            elif groups[i] == groups[j]:
                value = t * r
            else:
                value = 0.0
            row.append(value)
        rows.append(tuple(row))
    return tuple(rows)


@_equation("EQ-MEAS-MSA-033")
def _mapping_covariance(
    n: int,
    correlations: Mapping[tuple[int, int], float],
    tau2: float,
    u2: Sequence[float],
) -> Matrix:
    """Return ``Sigma`` for a stated correlation of laboratory effects.

    Args:
        n: Number of laboratories.
        correlations: Correlation of the effects keyed by index pair.
        tau2: Between-laboratory variance.
        u2: Squared stated standard uncertainties.

    Returns:
        ``tau^2 C + diag(u^2)``.

    Raises:
        ValueError: If an index is out of range or a correlation is not in
            ``(-1, 1)``.

    References:
        [EQ-MEAS-MSA-033].

    """
    c = [[0.0] * n for _ in range(n)]
    for (i, j), value in correlations.items():
        if not (0 <= i < n and 0 <= j < n) or i == j:
            raise ValueError("correlation pairs need two different valid indices")
        v = require_finite_real(value, name="correlation")
        if not -1.0 < v < 1.0:
            raise ValueError("correlations must lie in (-1, 1)")
        c[i][j] = c[j][i] = v
    return tuple(
        tuple(tau2 * c[i][j] + (tau2 + u2[i] if i == j else 0.0) for j in range(n))
        for i in range(n)
    )


@dataclass(frozen=True)
class CorrelatedConsensus:
    """Consensus value with correlated laboratory effects and the cost of ignoring them.

    Attributes:
        tau2: Between-laboratory variance used.
        tau2_method: ``"stated"`` or the estimator that supplied ``tau2``.
        mu: Generalized-least-squares consensus.
        u_mu: Its standard uncertainty ``1 / sqrt(1' Sigma^-1 1)``.
        weights: ``Sigma^-1 1 / (1' Sigma^-1 1)``; they sum to one and may be
            negative.
        covariance: ``Sigma``.
        independent_mu: Weighted mean with the weights ``1 / (tau^2 +
            u_i^2)`` that ignore the correlation.
        independent_u_stated: Standard uncertainty such an analyst states,
            ``1 / sqrt(sum 1 / (tau^2 + u_i^2))``.
        independent_u_true: Standard deviation that estimator really has,
            ``sqrt(w' Sigma w)``.
        level: Coverage probability the coverage below refers to.
        coverage_ignoring: Probability that ``independent_mu`` plus or minus
            the normal quantile times ``independent_u_stated`` covers ``mu``,
            ``2 Phi(z independent_u_stated / independent_u_true) - 1``.
        design_effect: ``u_mu^2`` divided by the variance ``1 / sum
            1 / (tau^2 + u_i^2)`` of the independent model.
        notes: Warnings that belong next to the result.

    References:
        [EQ-MEAS-MSA-033], [EQ-MEAS-MSA-034].

    """

    tau2: float
    tau2_method: str
    mu: float
    u_mu: float
    weights: tuple[float, ...]
    covariance: Matrix
    independent_mu: float
    independent_u_stated: float
    independent_u_true: float
    level: float
    coverage_ignoring: float
    design_effect: float
    notes: tuple[str, ...] = ()

    @_equation("EQ-MEAS-MSA-033")
    def interval(self, level: float | None = None) -> tuple[float, float]:
        """Return the normal interval of the generalized-least-squares value.

        Args:
            level: Coverage probability; default is the fit's ``level``.

        Returns:
            ``(mu - z u_mu, mu + z u_mu)``; exact when ``tau^2`` and the
            correlation structure are the true ones, because ``mu`` is then
            normal with variance ``u_mu^2``.

        References:
            [EQ-MEAS-MSA-033].

        """
        p = self.level if level is None else require_probability(level, name="level")
        z = _NORMAL.inv_cdf(0.5 + p / 2.0)
        return self.mu - z * self.u_mu, self.mu + z * self.u_mu


@_equation("EQ-MEAS-ILC-001")
@_equation("EQ-MEAS-MSA-033")
@_equation("EQ-MEAS-MSA-034")
@_scientific_method(
    "uncertis.correlated_consensus", operation="measurement.comparison.consensus_value"
)
def correlated_consensus(
    x: Sequence[float],
    u: Sequence[float],
    *,
    tau2: float | Method = "DL",
    groups: Sequence[Hashable] | None = None,
    rho: float = 0.0,
    correlations: Mapping[tuple[int, int], float] | None = None,
    level: float = 0.95,
) -> CorrelatedConsensus:
    """Return the generalized-least-squares consensus of correlated laboratories.

    ``x ~ N(mu 1, Sigma)`` with ``Sigma = tau^2 C + diag(u^2)``. The
    covariance structure is stated either by ``groups`` and ``rho`` (effects
    of two laboratories in the same group have correlation ``rho``) or by
    an explicit ``correlations`` mapping, not both. ``tau2`` is a number or
    the name of an estimator of
    :func:`uncertis.measurement.consensus_value` (``"DL"``, ``"PM"``,
    ``"ML"``, ``"REML"``, ``"FE"``), in which case that function estimates
    it with the same correlation. ``mu = 1' Sigma^-1 x / 1' Sigma^-1 1``
    with variance ``1 / 1' Sigma^-1 1`` (derived here).

    Args:
        x: Reported values.
        u: Stated standard uncertainties, positive.
        tau2: Between-laboratory variance or an estimator name.
        groups: Group label of each laboratory.
        rho: Within-group correlation of the laboratory effects.
        correlations: Explicit correlations of laboratory effects.
        level: Coverage probability for the comparison with the independent
            analysis.

    Returns:
        The fit; with ``rho = 0`` ``mu`` and ``u_mu`` equal those of
        ``consensus_value`` for the same ``tau2``.

    Raises:
        ValueError: If both ways of stating the correlation are given, the
            inputs are invalid or ``Sigma`` is not positive definite.

    Equation:
        [EQ-MEAS-MSA-033], [EQ-MEAS-MSA-034].

    References:
        [EQ-MEAS-ILC-001].

    """
    known_number(rho, "rho")
    known_labels(groups, "groups")
    if groups is not None and correlations:
        raise ValueError("state the correlation by groups and rho or by a mapping")
    p = require_probability(level, name="level")
    n = len(x)
    if len(u) != n or n < 2:
        raise ValueError("at least two results with one uncertainty each are required")
    xs = [require_finite_real(v, name="x") for v in x]
    us = [require_finite_real(v, name="u") for v in u]
    if any(not v > 0.0 for v in us):
        raise ValueError("stated standard uncertainties must be positive")
    u2 = [v * v for v in us]
    pairs: dict[tuple[int, int], float] | None = None
    if groups is not None:
        if len(groups) != n:
            raise ValueError("one group label per laboratory is required")
        if rho != 0.0:
            pairs = {
                (i, j): rho
                for i in range(n)
                for j in range(i + 1, n)
                if groups[i] == groups[j]
            }
    elif correlations:
        pairs = dict(correlations)
    if isinstance(tau2, str):
        t2 = consensus_value(xs, us, method=tau2, lab_effect_correlations=pairs).tau2
        label: str = tau2
    else:
        t2 = require_finite_real(tau2, name="tau2")
        if t2 < 0.0:
            raise ValueError("tau2 must be non-negative")
        label = "stated"
    if groups is not None:
        sigma = group_effect_covariance(groups, rho, t2, u2)
    else:
        sigma = _mapping_covariance(n, pairs or {}, t2, u2)
    ones = solve_spd(sigma, (1.0,) * n)
    precision = math.fsum(ones)
    weights = tuple(v / precision for v in ones)
    mu = math.fsum(w * v for w, v in zip(weights, xs, strict=True))
    u_mu = 1.0 / math.sqrt(precision)
    inv_var = [1.0 / (t2 + v) for v in u2]
    total = math.fsum(inv_var)
    w0 = [v / total for v in inv_var]
    mu0 = math.fsum(w * v for w, v in zip(w0, xs, strict=True))
    u_stated = 1.0 / math.sqrt(total)
    true_var = math.fsum(
        w0[i] * sigma[i][j] * w0[j] for i in range(n) for j in range(n)
    )
    u_true = math.sqrt(true_var)
    z = _NORMAL.inv_cdf(0.5 + p / 2.0)
    coverage = 2.0 * _NORMAL.cdf(z * u_stated / u_true) - 1.0
    notes = []
    if any(w < 0.0 for w in weights):
        notes.append(
            "some weights are negative: a laboratory strongly correlated with "
            "others is used to correct them"
        )
    return CorrelatedConsensus(
        t2,
        label,
        mu,
        u_mu,
        weights,
        sigma,
        mu0,
        u_stated,
        u_true,
        p,
        coverage,
        u_mu * u_mu * total,
        tuple(notes),
    )
