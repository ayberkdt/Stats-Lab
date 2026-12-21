"""Three-level and multivariate random-effects meta-analysis.

This module extends :mod:`uncertis.measurement.comparison.meta_heterogeneity` (which is
not changed) in two directions. Both models are derived here from the normal
likelihood of the stated covariance structure; no source read prints their
formulas, so every result is checked in the tests by an independent route
(dense matrices, finite differences, closed forms, simulation).

Three levels [EQ-MEAS-INT-050]. Estimates ``y_ij`` with known sampling
variances ``v_ij`` are nested in studies ``i``:

    ``y_ij = mu + u_i + w_ij + e_ij``,

``u_i ~ N(0, tau_b^2)`` (between studies), ``w_ij ~ N(0, tau_w^2)`` (between
estimates of one study), ``e_ij ~ N(0, v_ij)``. The covariance of study ``i``
is ``diag(v_i + tau_w^2) + tau_b^2 1 1'`` and its inverse and determinant have
closed forms, so the likelihood costs ``O(n)`` for ``n`` estimates. The
variance components are estimated by maximum likelihood (ML) or restricted
maximum likelihood (REML) with their analytic scores.

Several outcomes [EQ-MEAS-INT-051], [EQ-MEAS-INT-052]. Study ``i`` reports a
vector ``y_i`` of ``p`` effects with a known within-study covariance matrix
``S_i``; ``y_i ~ N(mu, S_i + T)`` with an unstructured (or diagonal)
between-study covariance matrix ``T``. The mean is the generalized least
squares solution for a given ``T``; ``T`` is estimated by an unweighted moment
equation (a linear system) or by ML or REML.

Not implemented here: missing outcomes within a study (every study reports
all ``p`` effects), moderators, a Knapp-Hartung type adjustment, intervals for
the variance components, and more than two levels.

References:
    [REF-VIECHTBAUER-2010] (Section 2.4 names the ML and REML estimators of
    the random-effects model; the multilevel and multivariate extensions are
    derived here).

"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.numerics.linalg import (
    cholesky,
    cholesky_semidefinite,
    inverse_spd,
    log_det_spd,
    lu_solve,
    symmetric_eigen,
)
from uncertis.numerics.optimize import brent_root, minimize_nelder_mead
from uncertis.stats.distributions import Normal

__all__ = [
    "MultivariateMeta",
    "ThreeLevelFit",
    "multivariate_between_moment",
    "multivariate_gls",
    "multivariate_log_likelihood",
    "multivariate_meta",
    "three_level_fit",
    "three_level_gls",
    "three_level_log_likelihood",
    "three_level_score",
]

_NORMAL = Normal(0.0, 1.0)
Method = Literal["ML", "REML"]
MultivariateMethod = Literal["MM", "ML", "REML"]
Structure = Literal["unstructured", "diagonal"]
Matrix = tuple[tuple[float, ...], ...]


# ================================================================ three levels


@dataclass(frozen=True)
class _Stats:
    """Study summaries at a given within-study component.

    Attributes:
        logs: ``sum_j log(v_ij + tau_w^2)`` per study.
        info: ``s_i = sum_j 1 / (v_ij + tau_w^2)`` per study.
        mean: ``ybar_i = sum_j y_ij / a_ij / s_i`` per study.
        resid: ``R_i = sum_j (y_ij - ybar_i)^2 / a_ij`` per study.

    References:
        [EQ-MEAS-INT-050].

    """

    logs: tuple[float, ...]
    info: tuple[float, ...]
    mean: tuple[float, ...]
    resid: tuple[float, ...]


@_equation("EQ-MEAS-INT-050")
def _clusters(
    effects: Sequence[float],
    variances: Sequence[float],
    groups: Sequence[Hashable],
    *,
    need_pair: bool = False,
) -> list[tuple[list[float], list[float]]]:
    """Validate the data and split it by study, in order of first appearance.

    Args:
        effects: Estimates.
        variances: Sampling variances of the estimates.
        groups: Study label of each estimate.
        need_pair: Require a study with two estimates (needed to estimate the
            two components; the likelihood itself is defined without it).

    Returns:
        ``[(y_i, v_i), ...]`` per study.

    Raises:
        ValueError: If the lengths differ, a variance is not positive, fewer
            than two studies are given or, with ``need_pair``, no study has
            two estimates.

    References:
        [EQ-MEAS-INT-050]. No mathematical equation is evaluated.

    """
    y = [require_finite_real(v, name="effects") for v in effects]
    v = [require_finite_real(s, name="variances") for s in variances]
    if not len(y) == len(v) == len(groups):
        raise ValueError("effects, variances and groups must have equal length")
    if any(not s > 0.0 for s in v):
        raise ValueError("variances must be positive")
    order: dict[Hashable, int] = {}
    out: list[tuple[list[float], list[float]]] = []
    for a, s, g in zip(y, v, groups, strict=True):
        if g not in order:
            order[g] = len(out)
            out.append(([], []))
        out[order[g]][0].append(a)
        out[order[g]][1].append(s)
    if len(out) < 2:
        raise ValueError("a multilevel model needs at least two studies")
    if need_pair and all(len(c[0]) == 1 for c in out):
        raise ValueError(
            "no study has two estimates: the two variance components are "
            "not separately identified"
        )
    return out


@_equation("EQ-MEAS-INT-050")
def _stats(clusters: list[tuple[list[float], list[float]]], tw: float) -> _Stats:
    """Return the study summaries at the within-study component ``tw``.

    Args:
        clusters: Output of :func:`_clusters`.
        tw: Within-study variance component, non-negative.

    Returns:
        The summaries ``(sum log a, s, ybar, R)`` per study.

    References:
        [EQ-MEAS-INT-050].

    """
    logs: list[float] = []
    info: list[float] = []
    mean: list[float] = []
    resid: list[float] = []
    for y, v in clusters:
        a = [s + tw for s in v]
        s_i = math.fsum(1.0 / x for x in a)
        m_i = math.fsum(b / x for b, x in zip(y, a, strict=True)) / s_i
        logs.append(math.fsum(math.log(x) for x in a))
        info.append(s_i)
        mean.append(m_i)
        resid.append(math.fsum((b - m_i) ** 2 / x for b, x in zip(y, a, strict=True)))
    return _Stats(tuple(logs), tuple(info), tuple(mean), tuple(resid))


@_equation("EQ-MEAS-INT-050")
def _profile(st: _Stats, tb: float) -> tuple[float, float, float]:
    """Return the generalized least squares mean and the criterion at ``tb``.

    Args:
        st: Study summaries.
        tb: Between-study variance component, non-negative.

    Returns:
        ``(mu, sum s/g, Q)`` with ``g_i = 1 + tb s_i``,
        ``mu = sum (s/g) ybar / sum (s/g)`` and
        ``Q = sum R_i + sum (s_i/g_i) (ybar_i - mu)^2``.

    References:
        [EQ-MEAS-INT-050].

    """
    w = [s / (1.0 + tb * s) for s in st.info]
    total = math.fsum(w)
    mu = math.fsum(a * m for a, m in zip(w, st.mean, strict=True)) / total
    q = math.fsum(st.resid) + math.fsum(
        a * (m - mu) ** 2 for a, m in zip(w, st.mean, strict=True)
    )
    return mu, total, q


@_equation("EQ-MEAS-INT-050")
def _criterion(st: _Stats, tb: float, restricted: bool) -> float:
    """Return the log-likelihood without its constants.

    Args:
        st: Study summaries.
        tb: Between-study variance component.
        restricted: Whether the restricted likelihood is used.

    Returns:
        ``-(1/2) [sum log a + sum log g + Q (+ log sum s/g)]``.

    References:
        [EQ-MEAS-INT-050].

    """
    _mu, total, q = _profile(st, tb)
    value = math.fsum(st.logs) + math.fsum(math.log1p(tb * s) for s in st.info) + q
    if restricted:
        value += math.log(total)
    return -0.5 * value


@_equation("EQ-MEAS-INT-050")
def _between_score(st: _Stats, tb: float, restricted: bool) -> float:
    """Return minus twice the derivative of the log-likelihood in ``tb``.

    Args:
        st: Study summaries.
        tb: Between-study variance component.
        restricted: Whether the restricted likelihood is used.

    Returns:
        ``sum s/g - sum s^2 d^2 / g^2 - [REML] sum (s/g)^2 / sum (s/g)``
        with ``d_i = ybar_i - mu``.

    References:
        [EQ-MEAS-INT-050].

    """
    mu, total, _q = _profile(st, tb)
    value = 0.0
    sq = 0.0
    for s, m in zip(st.info, st.mean, strict=True):
        g = 1.0 + tb * s
        value += s / g - (s / g) ** 2 * (m - mu) ** 2
        sq += (s / g) ** 2
    if restricted:
        value -= sq / total
    return value


@_equation("EQ-MEAS-INT-050")
def _best_between(st: _Stats, restricted: bool) -> float:
    """Return the maximizer of the likelihood in ``tb >= 0`` for fixed ``tw``.

    A geometric scan of the score finds every sign change from negative
    derivative to positive derivative of ``-2 l``; each is refined by Brent's
    method and the best of these and the boundary ``0`` by the criterion is
    returned.

    Args:
        st: Study summaries.
        restricted: Whether the restricted likelihood is used.

    Returns:
        The maximizing ``tau_b^2``.

    References:
        [EQ-MEAS-INT-050].

    """
    spread = max(st.mean) - min(st.mean)
    if spread == 0.0:
        return 0.0

    def score(t: float) -> float:
        """Return the score of ``-2 l`` at ``t``.

        Args:
            t: Between-study component.

        Returns:
            ``d(-2 l)/dt``.

        References:
            [EQ-MEAS-INT-050].

        """
        return _between_score(st, t, restricted)

    upper = spread * spread + max(1.0 / s for s in st.info)
    for _ in range(200):
        if score(upper) > 0.0:
            break
        upper *= 2.0
    grid = [0.0] + [upper * 10.0 ** (-8.0 + 8.0 * i / 24.0) for i in range(25)]
    vals = [score(t) for t in grid]
    cands = [0.0]
    for i in range(len(grid) - 1):
        if vals[i] < 0.0 <= vals[i + 1]:
            lo, hi = grid[i], grid[i + 1]
            root = brent_root(score, lo, hi, tolerance=1e-14 * max(hi, 1e-300))
            cands.append(float(root.root))
    return max(cands, key=lambda t: _criterion(st, t, restricted))


@_equation("EQ-MEAS-INT-050")
def _within_score(
    clusters: list[tuple[list[float], list[float]]],
    tw: float,
    tb: float,
    restricted: bool,
) -> float:
    """Return minus twice the derivative of the log-likelihood in ``tw``.

    Args:
        clusters: Output of :func:`_clusters`.
        tw: Within-study component.
        tb: Between-study component.
        restricted: Whether the restricted likelihood is used.

    Returns:
        ``D_w`` of [EQ-MEAS-INT-050], with the mean at its generalized least
        squares value (the envelope theorem makes the mean's own derivative
        drop out).

    References:
        [EQ-MEAS-INT-050].

    """
    st = _stats(clusters, tw)
    mu, total, _q = _profile(st, tb)
    value = 0.0
    dw = 0.0
    for (y, v), s in zip(clusters, st.info, strict=True):
        a = [x + tw for x in v]
        r = [b - mu for b in y]
        g = 1.0 + tb * s
        s2 = math.fsum(1.0 / (x * x) for x in a)
        u = math.fsum(b / x for b, x in zip(r, a, strict=True))
        c = math.fsum(b / (x * x) for b, x in zip(r, a, strict=True))
        r2 = math.fsum(b * b / (x * x) for b, x in zip(r, a, strict=True))
        value += s - tb * s2 / g - r2 + 2.0 * tb * u * c / g
        value -= tb * tb * u * u * s2 / (g * g)
        dw += s2 / (g * g)
    if restricted:
        value -= dw / total
    return value


@_equation("EQ-MEAS-INT-050")
def _level(level: float) -> float:
    """Validate a confidence level.

    Args:
        level: Candidate level.

    Returns:
        The level as a float.

    Raises:
        ValueError: If it is not strictly between 0 and 1.

    References:
        [EQ-MEAS-INT-050]. No mathematical equation is evaluated.

    """
    value = require_finite_real(level, name="level")
    if not 0.0 < value < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return value


@_equation("EQ-MEAS-INT-050")
def _check_components(tau_within2: float, tau_between2: float) -> tuple[float, float]:
    """Validate the two variance components.

    Args:
        tau_within2: Within-study component.
        tau_between2: Between-study component.

    Returns:
        Both as floats.

    Raises:
        ValueError: If either is negative or not finite.

    References:
        [EQ-MEAS-INT-050]. No mathematical equation is evaluated.

    """
    tw = require_finite_real(tau_within2, name="tau_within2")
    tb = require_finite_real(tau_between2, name="tau_between2")
    if tw < 0.0 or tb < 0.0:
        raise ValueError("variance components must be non-negative")
    return tw, tb


@_equation("EQ-MEAS-INT-050")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 2.4",
    review="pending",
    relation="background",
    note=(
        "The published independent random-effects likelihood does not cover "
        "within-cluster correlations or the two variance components profiled "
        "by this function."
    ),
)
@_scientific_method(
    "uncertis.three_level_log_likelihood",
    operation="measurement.meta.random_effects_likelihood",
)
def three_level_log_likelihood(
    effects: Sequence[float],
    variances: Sequence[float],
    groups: Sequence[Hashable],
    tau_within2: float,
    tau_between2: float,
    *,
    restricted: bool = False,
) -> float:
    """Return the profile log-likelihood of the three-level model.

    The mean is at its generalized-least-squares value. The constant
    ``-(n/2) log(2 pi)`` is kept for the maximum likelihood and left out for
    the restricted likelihood, as in
    :func:`uncertis.measurement.random_effects_log_likelihood`.

    Args:
        effects: Estimates ``y_ij``.
        variances: Their known sampling variances ``v_ij``, positive.
        groups: Study label of each estimate.
        tau_within2: Variance ``tau_w^2`` of the estimate-level effect.
        tau_between2: Variance ``tau_b^2`` of the study-level effect.
        restricted: ``True`` for the restricted log-likelihood.

    Returns:
        ``-(1/2) [n log 2 pi + sum_i (sum_j log a_ij + log g_i) + Q]`` with
        ``a_ij = v_ij + tau_w^2``, ``s_i = sum_j 1/a_ij``,
        ``g_i = 1 + tau_b^2 s_i`` and ``Q`` the generalized sum of squares;
        restricted: no ``2 pi`` term and ``+ log sum_i s_i/g_i`` inside.

    Raises:
        ValueError: If the data are invalid or a component is negative.

    Equation:
        [EQ-MEAS-INT-050].

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the likelihoods; the
        three-level form is derived here).

    """
    clusters = _clusters(effects, variances, groups)
    tw, tb = _check_components(tau_within2, tau_between2)
    st = _stats(clusters, tw)
    value = _criterion(st, tb, restricted)
    if restricted:
        return value
    return value - 0.5 * len(effects) * math.log(2.0 * math.pi)


@_equation("EQ-MEAS-INT-050")
@_scientific_method(
    "uncertis.three_level_gls", operation="measurement.meta.pooled_estimate"
)
def three_level_gls(
    effects: Sequence[float],
    variances: Sequence[float],
    groups: Sequence[Hashable],
    tau_within2: float,
    tau_between2: float,
) -> tuple[float, float]:
    """Return the pooled mean and its standard error for given components.

    Args:
        effects: Estimates ``y_ij``.
        variances: Their known sampling variances, positive.
        groups: Study label of each estimate.
        tau_within2: Within-study variance component.
        tau_between2: Between-study variance component.

    Returns:
        ``(mu, se)`` with ``mu = sum (s/g) ybar / sum (s/g)`` and
        ``se = (sum s/g)^(-1/2)``.

    Raises:
        ValueError: If the data are invalid or a component is negative.

    Equation:
        [EQ-MEAS-INT-050].

    References:
        [EQ-MEAS-INT-050] (generalized least squares, derived here and
        checked against the dense ``n x n`` solution in the tests).

    """
    clusters = _clusters(effects, variances, groups)
    tw, tb = _check_components(tau_within2, tau_between2)
    mu, total, _q = _profile(_stats(clusters, tw), tb)
    return mu, 1.0 / math.sqrt(total)


@_equation("EQ-MEAS-INT-050")
@_scientific_method(
    "uncertis.three_level_score", operation="measurement.meta.random_effects_likelihood"
)
def three_level_score(
    effects: Sequence[float],
    variances: Sequence[float],
    groups: Sequence[Hashable],
    tau_within2: float,
    tau_between2: float,
    *,
    restricted: bool = False,
) -> tuple[float, float]:
    """Return the derivatives of the profile log-likelihood in both components.

    Args:
        effects: Estimates ``y_ij``.
        variances: Their known sampling variances, positive.
        groups: Study label of each estimate.
        tau_within2: Within-study variance component.
        tau_between2: Between-study variance component.
        restricted: ``True`` for the restricted log-likelihood.

    Returns:
        ``(dl/d tau_w^2, dl/d tau_b^2)`` of the profile log-likelihood of
        :func:`three_level_log_likelihood`.

    Raises:
        ValueError: If the data are invalid or a component is negative.

    Equation:
        [EQ-MEAS-INT-050].

    References:
        [EQ-MEAS-INT-050] (derived here and checked against finite
        differences of the dense likelihood in the tests).

    """
    clusters = _clusters(effects, variances, groups)
    tw, tb = _check_components(tau_within2, tau_between2)
    st = _stats(clusters, tw)
    return (
        -0.5 * _within_score(clusters, tw, tb, restricted),
        -0.5 * _between_score(st, tb, restricted),
    )


@dataclass(frozen=True)
class ThreeLevelFit:
    """A fitted three-level random-effects model.

    Attributes:
        mean: Pooled mean ``mu``.
        standard_error: ``(sum_i s_i / g_i)^(-1/2)``.
        interval: Normal-theory interval of ``mu`` at ``level``.
        tau_within2: Estimated ``tau_w^2``.
        tau_between2: Estimated ``tau_b^2``.
        log_likelihood: Maximized log-likelihood of the method (constants as
            in :func:`three_level_log_likelihood`).
        method: ``"ML"`` or ``"REML"``.
        level: Confidence level of ``interval``.
        n_estimates: Number of estimates ``n``.
        n_studies: Number of studies ``k``.
        within_share: ``tau_w^2 / (tau_w^2 + tau_b^2)``, ``nan`` when both
            components are zero.

    References:
        [EQ-MEAS-INT-050].

    """

    mean: float
    standard_error: float
    interval: tuple[float, float]
    tau_within2: float
    tau_between2: float
    log_likelihood: float
    method: Method
    level: float
    n_estimates: int
    n_studies: int
    within_share: float


@_equation("EQ-MEAS-INT-050")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 2.4",
    review="pending",
    relation="background",
    note=(
        "Section 2.4 fits a single between-study heterogeneity variance and "
        "Section 6 states the independence restriction. It does not fit the "
        "nested three-level covariance model."
    ),
)
@_scientific_method(
    "uncertis.three_level_fit", operation="measurement.meta.random_effects_fit"
)
def three_level_fit(
    effects: Sequence[float],
    variances: Sequence[float],
    groups: Sequence[Hashable],
    *,
    method: Method = "REML",
    fix_within2: float | None = None,
    level: float = 0.95,
) -> ThreeLevelFit:
    """Fit the three-level random-effects model by ML or REML.

    For each ``tau_w^2`` the best ``tau_b^2`` is found from its score (a
    geometric scan, each sign change refined by Brent's method, the boundary
    zero included). The derivative of that profile in ``tau_w^2`` is the
    partial score at the profile maximizer (envelope theorem); its sign
    changes are refined the same way and the best of those and the boundary
    ``tau_w^2 = 0`` by the criterion is returned. Nothing assumes a single
    maximum.

    Args:
        effects: Estimates ``y_ij``.
        variances: Their known sampling variances, positive.
        groups: Study label of each estimate; at least two studies and one
            study with two estimates.
        method: ``"REML"`` (default) or ``"ML"``.
        fix_within2: When given, ``tau_w^2`` is held at this non-negative
            value and only ``tau_b^2`` is estimated (``0`` gives the model
            of study-level random effects only).
        level: Confidence level of the Wald interval, in ``(0, 1)``.

    Returns:
        The fit.

    Raises:
        ValueError: If the data are invalid, ``method`` is unknown or
            ``fix_within2`` is negative.

    Equation:
        [EQ-MEAS-INT-050].

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the ML and REML
        estimators; the three-level form is derived here).

    """
    if method not in ("ML", "REML"):
        raise ValueError("method must be 'ML' or 'REML'")
    restricted = method == "REML"
    conf = _level(level)
    clusters = _clusters(effects, variances, groups, need_pair=True)

    def inner(tw: float) -> float:
        """Return the maximizing ``tau_b^2`` at ``tw``.

        Args:
            tw: Within-study component.

        Returns:
            The best between-study component.

        References:
            [EQ-MEAS-INT-050].

        """
        return _best_between(_stats(clusters, tw), restricted)

    def outer(tw: float) -> float:
        """Return minus twice the profile derivative in ``tw``.

        Args:
            tw: Within-study component.

        Returns:
            ``D_w`` at the profile maximizer ``tau_b^2(tw)``.

        References:
            [EQ-MEAS-INT-050].

        """
        return _within_score(clusters, tw, inner(tw), restricted)

    def value(tw: float) -> float:
        """Return the profile criterion at ``tw``.

        Args:
            tw: Within-study component.

        Returns:
            The criterion at ``(tw, tau_b^2(tw))``.

        References:
            [EQ-MEAS-INT-050].

        """
        st = _stats(clusters, tw)
        return _criterion(st, _best_between(st, restricted), restricted)

    if fix_within2 is not None:
        tw_hat = require_finite_real(fix_within2, name="fix_within2")
        if tw_hat < 0.0:
            raise ValueError("fix_within2 must be non-negative")
    else:
        ys = [a for c in clusters for a in c[0]]
        vs = [a for c in clusters for a in c[1]]
        upper = (max(ys) - min(ys)) ** 2 + max(vs)
        for _ in range(200):
            if outer(upper) > 0.0:
                break
            upper *= 2.0
        grid = [0.0] + [upper * 10.0 ** (-8.0 + 8.0 * i / 24.0) for i in range(25)]
        vals = [outer(t) for t in grid]
        cands = [0.0]
        for i in range(len(grid) - 1):
            if vals[i] < 0.0 <= vals[i + 1]:
                lo, hi = grid[i], grid[i + 1]
                root = brent_root(outer, lo, hi, tolerance=1e-14 * max(hi, 1e-300))
                cands.append(float(root.root))
        tw_hat = max(cands, key=value)
    st = _stats(clusters, tw_hat)
    tb_hat = _best_between(st, restricted)
    mu, total, _q = _profile(st, tb_hat)
    se = 1.0 / math.sqrt(total)
    z = _NORMAL.quantile(0.5 + conf / 2.0)
    crit = _criterion(st, tb_hat, restricted)
    n = sum(len(c[0]) for c in clusters)
    loglik = crit if restricted else crit - 0.5 * n * math.log(2.0 * math.pi)
    spread = tw_hat + tb_hat
    return ThreeLevelFit(
        mean=mu,
        standard_error=se,
        interval=(mu - z * se, mu + z * se),
        tau_within2=tw_hat,
        tau_between2=tb_hat,
        log_likelihood=loglik,
        method=method,
        level=conf,
        n_estimates=n,
        n_studies=len(clusters),
        within_share=tw_hat / spread if spread > 0.0 else math.nan,
    )


# ============================================================== several outcomes


@_equation("EQ-MEAS-INT-051")
def _matrix(values: Sequence[Sequence[float]], name: str) -> Matrix:
    """Return a square matrix of finite floats.

    Args:
        values: Rows.
        name: Name for error messages.

    Returns:
        The matrix as a tuple of row tuples.

    Raises:
        ValueError: If the matrix is empty, ragged, not square, not finite
            or not symmetric to ``1e-10`` relative tolerance.

    References:
        [EQ-MEAS-INT-051]. No mathematical equation is evaluated.

    """
    rows = tuple(
        tuple(require_finite_real(x, name=name) for x in row) for row in values
    )
    p = len(rows)
    if p == 0 or any(len(r) != p for r in rows):
        raise ValueError(f"{name} must be a non-empty square matrix")
    scale = max(abs(x) for r in rows for x in r) or 1.0
    for i in range(p):
        for j in range(i):
            if abs(rows[i][j] - rows[j][i]) > 1e-10 * scale:
                raise ValueError(f"{name} must be symmetric")
    return tuple(
        tuple(0.5 * (rows[i][j] + rows[j][i]) for j in range(p)) for i in range(p)
    )


@_equation("EQ-MEAS-INT-051")
def _mm(a: Matrix, b: Matrix) -> Matrix:
    """Return the matrix product ``a b``.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        The product.

    References:
        [EQ-MEAS-INT-051]. Plain matrix product.

    """
    cols = list(zip(*b, strict=True))
    return tuple(
        tuple(math.fsum(x * y for x, y in zip(r, c, strict=True)) for c in cols)
        for r in a
    )


@_equation("EQ-MEAS-INT-051")
def _tr(a: Matrix) -> Matrix:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        Its transpose.

    References:
        [EQ-MEAS-INT-051]. Plain transpose.

    """
    return tuple(zip(*a, strict=True))


@_equation("EQ-MEAS-INT-051")
def _add(a: Matrix, b: Matrix, scale: float = 1.0) -> Matrix:
    """Return ``a + scale * b``.

    Args:
        a: First matrix.
        b: Second matrix.
        scale: Multiplier of ``b``.

    Returns:
        The sum.

    References:
        [EQ-MEAS-INT-051]. Plain sum.

    """
    return tuple(
        tuple(x + scale * y for x, y in zip(r, s, strict=True))
        for r, s in zip(a, b, strict=True)
    )


@_equation("EQ-MEAS-INT-051")
def _data(
    effects: Sequence[Sequence[float]],
    within: Sequence[Sequence[Sequence[float]]],
) -> tuple[list[tuple[float, ...]], list[Matrix]]:
    """Validate the effect vectors and within-study covariance matrices.

    Args:
        effects: ``k`` vectors of ``p`` effects.
        within: ``k`` symmetric positive-definite ``p x p`` matrices.

    Returns:
        The vectors and matrices in normalized form.

    Raises:
        ValueError: If the shapes disagree, fewer than two studies are
            given or a matrix is not positive definite.

    References:
        [EQ-MEAS-INT-051]. No mathematical equation is evaluated.

    """
    y = [tuple(require_finite_real(x, name="effects") for x in row) for row in effects]
    if len(y) < 2:
        raise ValueError("a meta-analysis needs at least two studies")
    if len(within) != len(y):
        raise ValueError("one within-study covariance matrix per study")
    p = len(y[0])
    if p == 0 or any(len(r) != p for r in y):
        raise ValueError("every study must report the same number of effects")
    s = [_matrix(m, "within") for m in within]
    for m in s:
        if len(m) != p:
            raise ValueError("within-study matrices must be p x p")
        cholesky(m)
    return y, s


@_equation("EQ-MEAS-INT-051")
def _between(between: Sequence[Sequence[float]], p: int) -> Matrix:
    """Validate a between-study covariance matrix.

    Args:
        between: Candidate ``p x p`` matrix.
        p: Number of effects.

    Returns:
        The matrix, symmetric and positive semidefinite.

    Raises:
        ValueError: If the shape is wrong or an eigenvalue is below
            ``-1e-10`` times the largest entry.

    References:
        [EQ-MEAS-INT-051]. No mathematical equation is evaluated.

    """
    t = _matrix(between, "between")
    if len(t) != p:
        raise ValueError("between must be p x p")
    values, _vectors = symmetric_eigen(t)
    scale = max(abs(x) for r in t for x in r) or 1.0
    if min(values) < -1e-10 * scale:
        raise ValueError("between must be positive semidefinite")
    return t


@_equation("EQ-MEAS-INT-051")
def _blocks(
    y: list[tuple[float, ...]], s: list[Matrix], t: Matrix
) -> tuple[tuple[float, ...], Matrix, list[Matrix], float]:
    """Return the GLS mean, information, block inverses and ``sum log det``.

    Args:
        y: Effect vectors.
        s: Within-study matrices.
        t: Between-study matrix.

    Returns:
        ``(mu, info, [V_i^-1], sum log det V_i)`` with ``V_i = S_i + T`` and
        ``info = sum V_i^-1``.

    References:
        [EQ-MEAS-INT-051].

    """
    p = len(t)
    invs: list[Matrix] = []
    logdet = 0.0
    info = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for yi, si in zip(y, s, strict=True):
        v = _add(si, t)
        w = inverse_spd(v)
        invs.append(w)
        logdet += log_det_spd(v)
        for a in range(p):
            for b in range(p):
                info[a][b] += w[a][b]
            rhs[a] += math.fsum(w[a][b] * yi[b] for b in range(p))
    info_m = tuple(tuple(r) for r in info)
    mu = tuple(lu_solve(info_m, tuple(rhs)))
    return mu, info_m, invs, logdet


@_equation("EQ-MEAS-INT-051")
def _criterion_mv(
    y: list[tuple[float, ...]], s: list[Matrix], t: Matrix, restricted: bool
) -> float:
    """Return the multivariate log-likelihood without constants.

    Args:
        y: Effect vectors.
        s: Within-study matrices.
        t: Between-study matrix.
        restricted: Whether the restricted likelihood is used.

    Returns:
        ``-(1/2) [sum log det V_i + sum r_i' V_i^-1 r_i (+ log det info)]``.

    References:
        [EQ-MEAS-INT-051].

    """
    mu, info, invs, logdet = _blocks(y, s, t)
    p = len(mu)
    quad = 0.0
    for yi, w in zip(y, invs, strict=True):
        r = [yi[a] - mu[a] for a in range(p)]
        quad += math.fsum(r[a] * w[a][b] * r[b] for a in range(p) for b in range(p))
    value = logdet + quad
    if restricted:
        value += log_det_spd(info)
    return -0.5 * value


@_equation("EQ-MEAS-INT-051")
@_scientific_method(
    "uncertis.multivariate_gls", operation="stats.inference.pooled_mean"
)
def multivariate_gls(
    effects: Sequence[Sequence[float]],
    within: Sequence[Sequence[Sequence[float]]],
    between: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], Matrix]:
    """Return the generalized least squares mean for a given ``T``.

    Args:
        effects: ``k`` vectors of ``p`` effects.
        within: ``k`` known within-study covariance matrices ``S_i``.
        between: The between-study covariance matrix ``T`` (positive
            semidefinite).

    Returns:
        ``(mu, cov)`` with ``mu = (sum V_i^-1)^-1 sum V_i^-1 y_i`` and
        ``cov = (sum V_i^-1)^-1``, ``V_i = S_i + T``.

    Raises:
        ValueError: If the shapes disagree or a matrix is not admissible.

    Equation:
        [EQ-MEAS-INT-051].

    References:
        [EQ-MEAS-INT-051] (generalized least squares, derived here and
        checked against the dense ``kp x kp`` solution in the tests).

    """
    y, s = _data(effects, within)
    t = _between(between, len(y[0]))
    mu, info, _invs, _logdet = _blocks(y, s, t)
    cov = inverse_spd(info)
    return mu, cov


@_equation("EQ-MEAS-INT-051")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 2.4",
    review="pending",
    relation="background",
    note=(
        "Section 6 explicitly says the model fitting functions assume "
        "independent outcomes and identifies correlated multivariate analysis "
        "as future work."
    ),
)
@_scientific_method(
    "uncertis.multivariate_log_likelihood",
    operation="stats.inference.random_effects_loglikelihood",
)
def multivariate_log_likelihood(
    effects: Sequence[Sequence[float]],
    within: Sequence[Sequence[Sequence[float]]],
    between: Sequence[Sequence[float]],
    *,
    restricted: bool = False,
) -> float:
    """Return the profile log-likelihood of the multivariate model.

    Args:
        effects: ``k`` vectors of ``p`` effects.
        within: ``k`` known within-study covariance matrices.
        between: The between-study covariance matrix ``T``.
        restricted: ``True`` for the restricted log-likelihood.

    Returns:
        ``-(1/2) [k p log 2 pi + sum log det V_i + sum r_i' V_i^-1 r_i]`` at
        the generalized least squares mean; restricted: no ``2 pi`` term and
        ``+ log det sum V_i^-1`` inside.

    Raises:
        ValueError: If the shapes disagree or a matrix is not admissible.

    Equation:
        [EQ-MEAS-INT-051].

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the likelihoods; the
        multivariate form is derived here).

    """
    y, s = _data(effects, within)
    t = _between(between, len(y[0]))
    value = _criterion_mv(y, s, t, restricted)
    if restricted:
        return value
    return value - 0.5 * len(y) * len(y[0]) * math.log(2.0 * math.pi)


@_equation("EQ-MEAS-INT-052")
def _moment_system(
    s: list[Matrix], p: int
) -> tuple[list[list[float]], list[Matrix], Matrix]:
    """Return the linear map of the moment equation and the within part.

    With ``W_i = S_i^-1``, ``A = sum W_i`` and ``P_ij = delta_ij I - A^-1 W_j``
    the expectation of ``Z = sum r_i r_i'`` is
    ``sum_ij P_ij (S_j + T) P_ij'``.

    Args:
        s: Within-study matrices.
        p: Number of effects.

    Returns:
        ``(M, W, E0)``: the ``p^2 x p^2`` matrix of ``T -> sum P_ij T P_ij'``
        acting on ``vec(T)`` (row-major), the precisions, and
        ``E0 = sum P_ij S_j P_ij'``.

    References:
        [EQ-MEAS-INT-052].

    """
    k = len(s)
    w = [inverse_spd(m) for m in s]
    a = [[math.fsum(w[i][r][c] for i in range(k)) for c in range(p)] for r in range(p)]
    ainv = inverse_spd(tuple(tuple(r) for r in a))
    ident = tuple(tuple(1.0 if r == c else 0.0 for c in range(p)) for r in range(p))
    big = [[0.0] * (p * p) for _ in range(p * p)]
    e0 = [[0.0] * p for _ in range(p)]
    for j in range(k):
        h = _mm(ainv, w[j])
        hit = _add(ident, h, -1.0)
        # for i != j, P_ij = -h (k - 1 times); for i = j, P_jj = I - h
        for pij, count in ((hit, 1), (h, k - 1)):
            for r in range(p):
                for c in range(p):
                    for aa in range(p):
                        for bb in range(p):
                            big[r * p + c][aa * p + bb] += (
                                count * pij[r][aa] * pij[c][bb]
                            )
            q = _mm(_mm(pij, s[j]), _tr(pij))
            for r in range(p):
                for c in range(p):
                    e0[r][c] += count * q[r][c]
    return big, w, tuple(tuple(r) for r in e0)


@_equation("EQ-MEAS-INT-052")
def _moment_raw(y: list[tuple[float, ...]], s: list[Matrix]) -> Matrix:
    """Return the untruncated unweighted moment estimate of ``T``.

    Args:
        y: Effect vectors.
        s: Within-study matrices.

    Returns:
        The symmetric solution of ``L(T) = Z - E0``.

    Raises:
        ValueError: If the linear map is singular.

    References:
        [EQ-MEAS-INT-052].

    """
    p = len(y[0])
    k = len(y)
    big, w, e0 = _moment_system(s, p)
    a = [[math.fsum(w[i][r][c] for i in range(k)) for c in range(p)] for r in range(p)]
    rhs_mu = [
        math.fsum(w[i][r][c] * y[i][c] for i in range(k) for c in range(p))
        for r in range(p)
    ]
    mu = lu_solve(tuple(tuple(r) for r in a), tuple(rhs_mu))
    z = [[0.0] * p for _ in range(p)]
    for yi in y:
        r = [yi[c] - mu[c] for c in range(p)]
        for a_ in range(p):
            for b_ in range(p):
                z[a_][b_] += r[a_] * r[b_]
    rhs = [z[r][c] - e0[r][c] for r in range(p) for c in range(p)]
    sol = lu_solve(tuple(tuple(r) for r in big), tuple(rhs))
    t = tuple(tuple(sol[r * p + c] for c in range(p)) for r in range(p))
    return tuple(tuple(0.5 * (t[r][c] + t[c][r]) for c in range(p)) for r in range(p))


@_equation("EQ-MEAS-INT-052")
def _project(t: Matrix) -> Matrix:
    """Return the nearest positive-semidefinite matrix by clipping eigenvalues.

    Args:
        t: Symmetric matrix.

    Returns:
        ``V max(Lambda, 0) V'`` for ``t = V Lambda V'``.

    References:
        [EQ-MEAS-INT-052].

    """
    p = len(t)
    values, vectors = symmetric_eigen(t)
    out = [[0.0] * p for _ in range(p)]
    for m in range(p):
        lam = max(values[m], 0.0)
        for r in range(p):
            for c in range(p):
                out[r][c] += lam * vectors[r][m] * vectors[c][m]
    return tuple(tuple(r) for r in out)


@_equation("EQ-MEAS-INT-052")
@_scientific_method(
    "uncertis.multivariate_between_moment",
    operation="stats.inference.between_study_covariance",
)
def multivariate_between_moment(
    effects: Sequence[Sequence[float]],
    within: Sequence[Sequence[Sequence[float]]],
    *,
    truncate: bool = True,
) -> Matrix:
    """Return the unweighted moment estimate of the between-study matrix.

    With ``W_i = S_i^-1``, ``mu_W = (sum W_i)^-1 sum W_i y_i`` and
    ``r_i = y_i - mu_W``, ``T`` solves the linear system
    ``sum_ij P_ij T P_ij' = sum r_i r_i' - sum_ij P_ij S_j P_ij'`` with
    ``P_ij = delta_ij I - (sum W)^-1 W_j``. Before truncation the estimator
    is exactly unbiased.

    Args:
        effects: ``k`` vectors of ``p`` effects.
        within: ``k`` known within-study covariance matrices.
        truncate: Replace negative eigenvalues by zero (default); ``False``
            returns the solution of the linear system.

    Returns:
        The symmetric ``p x p`` estimate.

    Raises:
        ValueError: If the shapes disagree or the linear map is singular
            (for example fewer studies than needed to identify ``T``).

    Equation:
        [EQ-MEAS-INT-052].

    References:
        [EQ-MEAS-INT-052] (moment equation derived here; its exact
        unbiasedness is checked by a dense expectation and by simulation).

    """
    y, s = _data(effects, within)
    raw = _moment_raw(y, s)
    return _project(raw) if truncate else raw


@dataclass(frozen=True)
class MultivariateMeta:
    """A fitted multivariate random-effects meta-analysis.

    Attributes:
        mean: Pooled mean vector.
        covariance: Covariance matrix of the pooled mean.
        standard_errors: Square roots of its diagonal.
        intervals: Normal-theory interval of each mean component.
        between: Estimated between-study covariance matrix ``T``.
        log_likelihood: Value of the criterion of the method at ``T`` (``nan``
            for the moment method), constants as in
            :func:`multivariate_log_likelihood`.
        method: ``"MM"``, ``"ML"`` or ``"REML"``.
        structure: ``"unstructured"`` or ``"diagonal"``.
        level: Confidence level of the intervals.
        n_studies: Number of studies ``k``.
        n_effects: Number of effects ``p``.

    References:
        [EQ-MEAS-INT-051], [EQ-MEAS-INT-052].

    """

    mean: tuple[float, ...]
    covariance: Matrix
    standard_errors: tuple[float, ...]
    intervals: tuple[tuple[float, float], ...]
    between: Matrix
    log_likelihood: float
    method: MultivariateMethod
    structure: Structure
    level: float
    n_studies: int
    n_effects: int


@_equation("EQ-MEAS-INT-052")
def _factor_to_matrix(x: Sequence[float], p: int, structure: Structure) -> Matrix:
    """Return ``T = L L'`` from the free parameters.

    Args:
        x: Entries of the lower factor (row-major lower triangle) or, for the
            diagonal structure, its ``p`` diagonal entries.
        p: Number of effects.
        structure: Parametrization.

    Returns:
        The positive-semidefinite matrix.

    References:
        [EQ-MEAS-INT-052]. ``T = L L'``.

    """
    if structure == "diagonal":
        return tuple(
            tuple(x[r] * x[r] if r == c else 0.0 for c in range(p)) for r in range(p)
        )
    low = [[0.0] * p for _ in range(p)]
    idx = 0
    for r in range(p):
        for c in range(r + 1):
            low[r][c] = x[idx]
            idx += 1
    return tuple(
        tuple(math.fsum(low[r][m] * low[c][m] for m in range(p)) for c in range(p))
        for r in range(p)
    )


@_equation("EQ-MEAS-INT-052")
def _matrix_to_factor(t: Matrix, structure: Structure) -> list[float]:
    """Return free parameters whose factor reproduces ``t``.

    Args:
        t: Positive-semidefinite matrix (diagonal for the diagonal structure).
        structure: Parametrization.

    Returns:
        The lower-factor entries or the square roots of the diagonal.

    References:
        [EQ-MEAS-INT-052]. Cholesky factor of ``T``.

    """
    p = len(t)
    if structure == "diagonal":
        return [math.sqrt(max(t[r][r], 0.0)) for r in range(p)]
    low = cholesky_semidefinite(t)
    return [low[r][c] for r in range(p) for c in range(r + 1)]


@_equation("EQ-MEAS-INT-051")
@_equation("EQ-MEAS-INT-052")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 2.4",
    review="pending",
    relation="background",
    note=(
        "The methods surveyed operate on independent outcomes. Section 6 "
        "places fitting correlated multivariate effects outside the package "
        "version documented in the paper."
    ),
)
@_scientific_method(
    "uncertis.multivariate_meta", operation="measurement.meta.random_effects_fit"
)
def multivariate_meta(
    effects: Sequence[Sequence[float]],
    within: Sequence[Sequence[Sequence[float]]],
    *,
    method: MultivariateMethod = "REML",
    structure: Structure = "unstructured",
    level: float = 0.95,
) -> MultivariateMeta:
    """Fit the multivariate random-effects meta-analysis.

    ``"MM"`` uses :func:`multivariate_between_moment`. ``"ML"`` and
    ``"REML"`` maximize the likelihood over ``T = L L'`` (``L`` lower
    triangular, so the boundary of singular ``T`` is reached) with
    Nelder-Mead started from the moment estimate, a small multiple of the
    identity and zero; the best result is polished by restarts.
    ``structure="diagonal"`` forces independent between-study effects, so that
    with diagonal within-study matrices the analysis separates into ``p``
    univariate analyses.

    Args:
        effects: ``k`` vectors of ``p`` effects.
        within: ``k`` known within-study covariance matrices.
        method: ``"REML"`` (default), ``"ML"`` or ``"MM"``.
        structure: ``"unstructured"`` or ``"diagonal"``.
        level: Confidence level of the intervals, in ``(0, 1)``.

    Returns:
        The fit.

    Raises:
        ValueError: If the shapes disagree or ``method`` or ``structure`` is
            unknown.

    Equation:
        [EQ-MEAS-INT-051], [EQ-MEAS-INT-052].

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the ML and REML
        estimators; the multivariate form is derived here).

    """
    if method not in ("MM", "ML", "REML"):
        raise ValueError("method must be 'MM', 'ML' or 'REML'")
    if structure not in ("unstructured", "diagonal"):
        raise ValueError("structure must be 'unstructured' or 'diagonal'")
    conf = _level(level)
    y, s = _data(effects, within)
    p = len(y[0])
    k = len(y)
    raw = _project(_moment_raw(y, s))
    if structure == "diagonal":
        raw = tuple(
            tuple(raw[r][c] if r == c else 0.0 for c in range(p)) for r in range(p)
        )
    if method == "MM":
        t_hat = raw
        loglik = math.nan
    else:
        restricted = method == "REML"

        def objective(x: Sequence[float]) -> float:
            """Return minus the criterion at the factor ``x``.

            Args:
                x: Free parameters of ``T``.

            Returns:
                ``-(criterion)``.

            References:
                [EQ-MEAS-INT-051].

            """
            return -_criterion_mv(y, s, _factor_to_matrix(x, p, structure), restricted)

        scale = max(raw[r][r] for r in range(p))
        scale = scale if scale > 0.0 else max(m[r][r] for m in s for r in range(p))
        free = len(_matrix_to_factor(raw, structure))
        small = tuple(
            tuple(0.1 * scale if r == c else 0.0 for c in range(p)) for r in range(p)
        )
        starts = [
            _matrix_to_factor(raw, structure),
            _matrix_to_factor(small, structure),
            [0.0] * free,
        ]
        best_x: list[float] | None = None
        best_v = math.inf
        for x0 in starts:
            x = list(x0)
            v = objective(x)
            for _ in range(8):
                res = minimize_nelder_mead(
                    objective,
                    x,
                    initial_step=0.3,
                    tolerance=1e-14,
                    max_evaluations=40_000,
                )
                done = v - res.value <= 1e-13 * max(1.0, abs(v))
                x, v = list(res.x), min(v, res.value)
                if done:
                    break
            if v < best_v:
                best_v, best_x = v, x
        assert best_x is not None
        t_hat = _factor_to_matrix(best_x, p, structure)
        loglik = -best_v
        if not restricted:
            loglik -= 0.5 * k * p * math.log(2.0 * math.pi)
    _mu, info, _invs, _logdet = _blocks(y, s, t_hat)
    cov = inverse_spd(info)
    z = _NORMAL.quantile(0.5 + conf / 2.0)
    mean = tuple(_mu)
    se = tuple(math.sqrt(cov[r][r]) for r in range(p))
    return MultivariateMeta(
        mean=mean,
        covariance=cov,
        standard_errors=se,
        intervals=tuple((mean[r] - z * se[r], mean[r] + z * se[r]) for r in range(p)),
        between=t_hat,
        log_likelihood=loglik,
        method=method,
        structure=structure,
        level=conf,
        n_studies=k,
        n_effects=p,
    )
