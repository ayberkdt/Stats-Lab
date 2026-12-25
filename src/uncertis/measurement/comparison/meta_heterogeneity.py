"""Heterogeneity estimators of the random-effects meta-analysis model.

The random-effects model for ``k`` study effects ``y_i`` with known sampling
variances ``v_i`` is ``y_i = mu + u_i + e_i`` with ``u_i ~ N(0, tau^2)`` and
``e_i ~ N(0, v_i)``. Six estimators of ``tau^2`` are given
[EQ-MEAS-INT-030]:

- ``"HE"`` the Hedges (unweighted moment) estimator,
- ``"DL"`` the DerSimonian-Laird (weighted moment) estimator,
- ``"SJ"`` the Sidik-Jonkman one-step reweighted estimator,
- ``"PM"`` the Paule-Mandel root of the generalized Q equation,
- ``"ML"`` the maximum-likelihood estimator and
- ``"REML"`` the restricted maximum-likelihood estimator.

The source paper (Viechtbauer 2010) names these estimators and prints the
REML results of the BCG vaccine example, not the formulas of the others; the
formulas are derived here (``HE``, ``DL``, ``PM``, ``ML``, ``REML``), and
agree with the R source of metafor 5.2-1 [REF-METAFOR-SOURCE-5-2-1], which
also defines ``SJ`` (``rma.uni.R``, lines 1654-1672). They are checked by
independent routes in the tests. The
mixed-effects model with moderators stays in
:mod:`uncertis.measurement.comparison.meta_regression`; here the model has an intercept
only.

The Q-profile interval of ``tau^2`` of
:func:`uncertis.measurement.tau2_q_profile_interval` is linked to this model
with the matching intervals of ``I^2`` and ``H^2`` [EQ-MEAS-INT-031].
Exact and sampled permutation tests of the mean (random signs) and of a
moderator (random row order of the design) are in
:func:`sign_permutation_test` and :func:`moderator_permutation_test`
[EQ-MEAS-INT-032].

References:
    [REF-VIECHTBAUER-2010], [REF-DERSIMONIAN-LAIRD-1986],
    [REF-PAULE-MANDEL-1982], [REF-HIGGINS-THOMPSON-2002],
    [REF-METAFOR-SOURCE-5-2-1].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import integer_at_least
from uncertis.core.random_streams import check_seed
from uncertis.measurement.comparison.meta_regression import meta_regression
from uncertis.measurement.quality_control.msa_intervals import (
    TauSquaredInterval,
    tau2_q_profile_interval,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "HeterogeneityInterval",
    "PermutationTest",
    "Tau2Estimate",
    "heterogeneity_interval",
    "moderator_permutation_test",
    "random_effects_log_likelihood",
    "sign_permutation_test",
    "tau2_boundary_lr",
    "tau2_estimate",
    "tau2_estimates",
]

Tau2Method = Literal["HE", "DL", "SJ", "PM", "ML", "REML"]
_METHODS: tuple[Tau2Method, ...] = ("HE", "DL", "SJ", "PM", "ML", "REML")
_TIE = 1e-9


# --------------------------------------------------------------- helpers


@_equation("EQ-MEAS-INT-030")
def _checked(
    effects: Sequence[float], variances: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Validate study effects and their sampling variances.

    Args:
        effects: Study effects.
        variances: Sampling variances.

    Returns:
        Both sequences as lists of floats.

    Raises:
        ValueError: If the lengths differ, fewer than two studies are given
            or a variance is not positive.

    References:
        [EQ-MEAS-INT-030]. No mathematical equation is evaluated.

    """
    y = [require_finite_real(v, name="effects") for v in effects]
    s = [require_finite_real(v, name="variances") for v in variances]
    if len(y) != len(s):
        raise ValueError("effects and variances must have the same length")
    if len(y) < 2:
        raise ValueError("a random-effects model needs at least two studies")
    if any(not v > 0.0 for v in s):
        raise ValueError("variances must be positive")
    return y, s


@_equation("EQ-MEAS-INT-030")
def _gls(
    y: Sequence[float], v: Sequence[float], tau2: float
) -> tuple[float, float, float]:
    """Return the weighted mean, the sum of weights and ``Q`` at ``tau^2``.

    Args:
        y: Study effects.
        v: Sampling variances.
        tau2: Between-study variance, non-negative.

    Returns:
        ``(mu, S, Q)`` with ``w_i = 1 / (v_i + tau^2)``, ``S = sum w``,
        ``mu = sum w y / S`` and ``Q = sum w (y - mu)^2``.

    References:
        [EQ-MEAS-INT-030].

    """
    w = [1.0 / (s + tau2) for s in v]
    total = math.fsum(w)
    mu = math.fsum(a * b for a, b in zip(w, y, strict=True)) / total
    q = math.fsum(a * (b - mu) ** 2 for a, b in zip(w, y, strict=True))
    return mu, total, q


@_equation("EQ-MEAS-INT-030")
def _score(
    y: Sequence[float], v: Sequence[float], tau2: float, restricted: bool
) -> float:
    """Return twice the derivative of the log-likelihood in ``tau^2``.

    Args:
        y: Study effects.
        v: Sampling variances.
        tau2: Between-study variance.
        restricted: Whether the restricted likelihood is used.

    Returns:
        ``sum w^2 r^2 - sum w`` (maximum likelihood) plus
        ``sum w^2 / sum w`` (restricted), with ``r = y - mu_w``.

    References:
        [EQ-MEAS-INT-030].

    """
    sw = swy = 0.0
    w = []
    for s, a in zip(v, y, strict=True):
        wi = 1.0 / (s + tau2)
        w.append(wi)
        sw += wi
        swy += wi * a
    mu = swy / sw
    value = 0.0
    sq = 0.0
    for wi, a in zip(w, y, strict=True):
        value += wi * wi * (a - mu) ** 2 - wi
        sq += wi * wi
    if restricted:
        value += sq / sw
    return value


@_equation("EQ-MEAS-INT-030")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Sections 2.2 and 2.4, random-effects model and model fitting",
    review="locator_checked",
    relation="background",
    note=(
        "Defines the independent additive variance model and identifies ML and "
        "REML. The profiled formulas follow algebraically from that model."
    ),
)
@_scientific_method(
    "uncertis.random_effects_log_likelihood",
    operation="stats.inference.random_effects_loglikelihood",
)
def random_effects_log_likelihood(
    effects: Sequence[float],
    variances: Sequence[float],
    tau2: float,
    *,
    restricted: bool = False,
) -> float:
    """Return the profile log-likelihood of ``tau^2``.

    The mean is at its generalized-least-squares value for ``tau^2``. The
    constants that do not depend on ``tau^2`` are kept for the maximum
    likelihood and left out for the restricted likelihood, so differences
    between values of ``tau^2`` are exact in both.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        tau2: Between-study variance, non-negative.
        restricted: ``True`` for the restricted log-likelihood.

    Returns:
        ``-(1/2) [k log(2 pi) + sum log(v_i + tau^2) + Q(tau^2)]`` and, when
        restricted, ``-(1/2) [sum log(v_i + tau^2) + Q + log sum w]``.

    Raises:
        ValueError: If the inputs are invalid or ``tau2`` is negative.

    Equation:
        [EQ-MEAS-INT-030].

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the likelihood estimators;
        the criterion is derived here).

    """
    y, v = _checked(effects, variances)
    t = require_finite_real(tau2, name="tau2")
    if t < 0.0:
        raise ValueError("tau2 must be non-negative")
    _mu, total, q = _gls(y, v, t)
    logs = math.fsum(math.log(s + t) for s in v)
    if restricted:
        return -0.5 * (logs + q + math.log(total))
    return -0.5 * (len(y) * math.log(2.0 * math.pi) + logs + q)


@_equation("EQ-MEAS-INT-030")
def _log_criterion(
    y: Sequence[float], v: Sequence[float], tau2: float, restricted: bool
) -> float:
    """Return the profile log-likelihood up to a constant.

    Args:
        y: Study effects.
        v: Sampling variances.
        tau2: Between-study variance.
        restricted: Whether the restricted likelihood is used.

    Returns:
        ``-(1/2) [sum log(v + tau^2) + Q (+ log sum w)]``.

    References:
        [EQ-MEAS-INT-030].

    """
    _mu, total, q = _gls(y, v, tau2)
    value = -0.5 * (math.fsum(math.log(s + tau2) for s in v) + q)
    if restricted:
        value -= 0.5 * math.log(total)
    return value


@_equation("EQ-MEAS-INT-030")
def _likelihood_maximum(
    y: Sequence[float], v: Sequence[float], restricted: bool
) -> float:
    """Return the maximizer of the (restricted) likelihood over ``tau^2 >= 0``.

    A geometric scan of the score finds every sign change from positive to
    negative; each is refined by Brent's method, and the best of these and the
    boundary ``0`` by the criterion is returned. No assumption of a single
    maximum is made.

    Args:
        y: Study effects.
        v: Sampling variances.
        restricted: Whether the restricted likelihood is used.

    Returns:
        The estimate of ``tau^2``.

    References:
        [EQ-MEAS-INT-030].

    """
    spread = max(y) - min(y)
    if spread == 0.0:
        return 0.0

    def score_at(t: float) -> float:
        """Return the score at ``t``.

        Args:
            t: Between-study variance.

        Returns:
            Twice the derivative of the log-likelihood.

        References:
            [EQ-MEAS-INT-030].

        """
        return _score(y, v, t, restricted)

    upper = spread * spread + max(v)
    for _ in range(200):
        if score_at(upper) < 0.0:
            break
        upper *= 2.0
    grid = [0.0] + [upper * 10.0 ** (-8.0 + 8.0 * i / 24.0) for i in range(25)]
    scores = [score_at(t) for t in grid]
    candidates = [0.0]
    for i in range(len(grid) - 1):
        if scores[i] > 0.0 >= scores[i + 1]:
            lo, hi = grid[i], grid[i + 1]
            root = brent_root(
                score_at,
                lo,
                hi,
                tolerance=1e-14 * max(hi, 1e-300),
            ).root
            candidates.append(float(root))
    return max(candidates, key=lambda t: _log_criterion(y, v, t, restricted))


@_equation("EQ-MEAS-CAL-040")
@_equation("EQ-MEAS-INT-030")
@_scientific_method(
    "uncertis.tau2_boundary_lr", operation="measurement.comparison.tau2_boundary_test"
)
def tau2_boundary_lr(
    effects: Sequence[float],
    variances: Sequence[float],
    *,
    restricted: bool = True,
) -> tuple[float, float]:
    """Return the likelihood-ratio statistic of ``tau^2 = 0`` and the maximizer.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        restricted: Whether the restricted likelihood is used.

    Returns:
        ``(LR, tau2)`` with ``LR = 2 (l(tau2) - l(0))`` at the (restricted)
        maximum-likelihood estimate; ``LR`` is never negative because the
        boundary value is among the candidates of the maximization.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-INT-030], [EQ-MEAS-CAL-040].

    References:
        Derived here: the statistic whose boundary reference law is in
        [EQ-MEAS-CAL-040].

    """
    y, v = _checked(effects, variances)
    tau2 = _likelihood_maximum(y, v, restricted)
    gain = _log_criterion(y, v, tau2, restricted) - _log_criterion(
        y, v, 0.0, restricted
    )
    return max(0.0, 2.0 * gain), tau2


@_equation("EQ-MEAS-INT-030")
@_source(
    "REF-PAULE-MANDEL-1982",
    where="Section 4, Eq. (5)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
def _paule_mandel(y: Sequence[float], v: Sequence[float]) -> float:
    """Solve ``Q(tau^2) = k - 1`` for ``tau^2 >= 0``.

    Args:
        y: Study effects.
        v: Sampling variances.

    Returns:
        The root, or zero when ``Q(0) <= k - 1``.

    References:
        [EQ-MEAS-INT-030], [REF-PAULE-MANDEL-1982, Section 4, Eq. (5)].

    """
    dof = len(y) - 1

    def gap(t: float) -> float:
        """Return ``Q(t) - (k - 1)``.

        Args:
            t: Between-study variance.

        Returns:
            The generalized Q statistic minus its degrees of freedom.

        References:
            [EQ-MEAS-INT-030], [REF-PAULE-MANDEL-1982].

        """
        return _gls(y, v, t)[2] - dof

    if gap(0.0) <= 0.0:
        return 0.0
    upper = (max(y) - min(y)) ** 2 + max(v)
    for _ in range(300):
        if gap(upper) < 0.0:
            break
        upper *= 2.0
    return float(brent_root(gap, 0.0, upper, tolerance=1e-15 * upper).root)


@_equation("EQ-MEAS-INT-030")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
def _moment_estimates(y: Sequence[float], v: Sequence[float]) -> tuple[float, float]:
    """Return the unconstrained Hedges and DerSimonian-Laird estimates.

    Args:
        y: Study effects.
        v: Sampling variances.

    Returns:
        ``(HE, DL)`` before truncation at zero: ``HE = sum (y - ybar)^2 /
        (k - 1) - mean(v)`` and ``DL = (Q - (k - 1)) / (S1 - S2 / S1)`` with
        ``S1 = sum 1/v`` and ``S2 = sum 1/v^2``.

    References:
        [EQ-MEAS-INT-030], [REF-DERSIMONIAN-LAIRD-1986].

    """
    k = len(y)
    ybar = math.fsum(y) / k
    he = math.fsum((a - ybar) ** 2 for a in y) / (k - 1) - math.fsum(v) / k
    w = [1.0 / s for s in v]
    s1 = math.fsum(w)
    s2 = math.fsum(a * a for a in w)
    q = _gls(y, v, 0.0)[2]
    dl = (q - (k - 1)) / (s1 - s2 / s1)
    return he, dl


@_equation("EQ-MEAS-INT-030")
@_source("REF-METAFOR-SOURCE-5-2-1", where=None, relation="background")
def _sidik_jonkman(
    y: Sequence[float], v: Sequence[float], start: float | None
) -> float:
    """Return the Sidik-Jonkman estimate.

    Args:
        y: Study effects.
        v: Sampling variances.
        start: Starting value ``tau_0^2``; ``None`` for
            ``sum (y - ybar)^2 / k``.

    Returns:
        ``tau_0^2 Q(tau_0^2) / (k - 1)``, which is
        ``sum w_i (y_i - mu_w)^2 / (k - 1)`` with the weights
        ``w_i = 1 / (v_i / tau_0^2 + 1)``.

    References:
        [EQ-MEAS-INT-030], [REF-METAFOR-SOURCE-5-2-1] (`rma.uni.R`, lines
        1654-1672): ``tau_0^2 = var(y) (k - 1) / k``, weights
        ``1 / (v + tau_0^2)``, ``tau^2 = tau_0^2 RSS / (k - p)`` with
        ``p = 1`` here.

    """
    k = len(y)
    if start is None:
        ybar = math.fsum(y) / k
        t0 = math.fsum((a - ybar) ** 2 for a in y) / k
    else:
        t0 = start
    return t0 * _gls(y, v, t0)[2] / (k - 1)


@_equation("EQ-MEAS-INT-030")
def _tau2_value(
    y: Sequence[float],
    v: Sequence[float],
    method: Tau2Method,
    sj_start: float | None = None,
) -> float:
    """Return the truncated estimate of ``tau^2`` for one method.

    Args:
        y: Study effects.
        v: Sampling variances.
        method: One of the six estimators.
        sj_start: Starting value of the Sidik-Jonkman estimator.

    Returns:
        The non-negative estimate.

    Raises:
        ValueError: If ``method`` is unknown.

    References:
        [EQ-MEAS-INT-030].

    """
    if method == "HE":
        return max(0.0, _moment_estimates(y, v)[0])
    if method == "DL":
        return max(0.0, _moment_estimates(y, v)[1])
    if method == "SJ":
        return _sidik_jonkman(y, v, sj_start)
    if method == "PM":
        return _paule_mandel(y, v)
    if method == "ML":
        return _likelihood_maximum(y, v, False)
    if method == "REML":
        return _likelihood_maximum(y, v, True)
    raise ValueError(f"method must be one of {_METHODS}")


# ------------------------------------------------------------- estimates


@dataclass(frozen=True)
class Tau2Estimate:
    """An estimate of ``tau^2`` with the pooled mean at that estimate.

    Attributes:
        method: ``"HE"``, ``"DL"``, ``"SJ"``, ``"PM"``, ``"ML"`` or ``"REML"``.
        k: Number of studies.
        tau2: Estimate, truncated at zero.
        tau2_unconstrained: Estimate before truncation for ``"HE"`` and
            ``"DL"``; equal to ``tau2`` for the other estimators, which stay
            in ``tau^2 >= 0`` by construction.
        tau: ``sqrt(tau2)``.
        mean: Pooled effect at the weights ``1 / (v_i + tau2)``.
        mean_se: ``1 / sqrt(sum w)``, the model-based standard error.
        tau2_se: Standard error of ``tau2`` from the expected information
            (``sqrt(2 / sum w^2)`` for ``"ML"``, ``sqrt(2 / tr P^2)`` for
            ``"REML"``); ``None`` for the other estimators.
        q: Cochran's ``Q`` at the weights ``1 / v_i``.
        q_p_value: Upper tail of chi-square on ``k - 1`` degrees of freedom.
        typical_variance: ``s^2 = (k - 1) sum w / ((sum w)^2 - sum w^2)`` at
            the weights ``1 / v_i``.
        i2: ``tau2 / (tau2 + s^2)`` as a fraction.
        h2: ``(tau2 + s^2) / s^2``.
        notes: Remarks that belong next to the number.

    References:
        [EQ-MEAS-INT-030], [REF-HIGGINS-THOMPSON-2002].

    """

    method: str
    k: int
    tau2: float
    tau2_unconstrained: float
    tau: float
    mean: float
    mean_se: float
    tau2_se: float | None
    q: float
    q_p_value: float
    typical_variance: float
    i2: float
    h2: float
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-031")
@_source("REF-HIGGINS-THOMPSON-2002", where=None, relation="background")
def _typical_variance(v: Sequence[float]) -> float:
    """Return the typical within-study variance of Higgins and Thompson.

    Args:
        v: Sampling variances.

    Returns:
        ``(k - 1) S1 / (S1^2 - S2)`` with ``S1 = sum 1/v`` and
        ``S2 = sum 1/v^2``.

    References:
        [EQ-MEAS-INT-031], [REF-HIGGINS-THOMPSON-2002].

    """
    w = [1.0 / s for s in v]
    s1 = math.fsum(w)
    s2 = math.fsum(a * a for a in w)
    return (len(v) - 1) * s1 / (s1 * s1 - s2)


@_equation("EQ-MEAS-INT-030")
def _tau2_standard_error(
    v: Sequence[float], tau2: float, method: Tau2Method
) -> float | None:
    """Return the standard error of ``tau^2`` from the expected information.

    Args:
        v: Sampling variances.
        tau2: The estimate.
        method: Estimator.

    Returns:
        ``sqrt(2 / sum w^2)`` for ML, ``sqrt(2 / tr P^2)`` for REML with
        ``tr P^2 = sum w^2 - 2 sum w^3 / S + (sum w^2 / S)^2``, otherwise
        ``None``.

    References:
        [EQ-MEAS-INT-030].

    """
    if method not in ("ML", "REML"):
        return None
    w = [1.0 / (s + tau2) for s in v]
    w2 = math.fsum(a * a for a in w)
    if method == "ML":
        return math.sqrt(2.0 / w2)
    total = math.fsum(w)
    w3 = math.fsum(a**3 for a in w)
    return math.sqrt(2.0 / (w2 - 2.0 * w3 / total + (w2 / total) ** 2))


@_equation("EQ-MEAS-INT-030")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
@_source(
    "REF-PAULE-MANDEL-1982",
    where="Section 4, Eq. (5)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_source(
    "REF-VIECHTBAUER-2010",
    where="Sections 2.4 and 3.3, Amount of heterogeneity",
    review="locator_checked",
    relation="background",
    note=(
        "Lists the estimators and the corresponding configuration options. The "
        "library also implements Paule-Mandel, which is not listed there."
    ),
)
@_scientific_method(
    "uncertis.tau2_estimate",
    operation="measurement.comparison.between_study_variance_estimate",
)
def tau2_estimate(
    effects: Sequence[float],
    variances: Sequence[float],
    *,
    method: Tau2Method = "REML",
    sj_start: float | None = None,
) -> Tau2Estimate:
    """Estimate ``tau^2`` of the random-effects model by one method.

    With ``w_i = 1 / v_i``, ``S1 = sum w``, ``S2 = sum w^2``,
    ``Q = sum w (y - mu_w)^2`` and ``Q(t)`` the same statistic at the weights
    ``1 / (v_i + t)``:

    - ``HE``: ``sum (y - ybar)^2 / (k - 1) - mean(v)``;
    - ``DL``: ``(Q - (k - 1)) / (S1 - S2 / S1)``;
    - ``SJ``: ``t0 Q(t0) / (k - 1)`` with ``t0 = sum (y - ybar)^2 / k`` (or
      ``sj_start``);
    - ``PM``: the root of ``Q(t) = k - 1``, zero when ``Q(0) <= k - 1``;
    - ``ML`` and ``REML``: the maximizer of the (restricted) profile
      likelihood over ``t >= 0``.

    ``HE`` and ``DL`` are truncated at zero and report the unconstrained value
    too.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        method: Estimator of ``tau^2``.
        sj_start: Starting value of ``"SJ"``; positive. Ignored otherwise.

    Returns:
        The estimate with the pooled mean, ``Q``, ``I^2`` and ``H^2``.

    Raises:
        ValueError: If the inputs are invalid, ``method`` is unknown or
            ``sj_start`` is not positive.

    Equation:
        [EQ-MEAS-INT-030].

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the estimators; the
        formulas are derived here), [REF-DERSIMONIAN-LAIRD-1986],
        [REF-PAULE-MANDEL-1982, Section 4, Eq. (5)].

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    y, v = _checked(effects, variances)
    if (
        sj_start is not None
        and not require_finite_real(sj_start, name="sj_start") > 0.0
    ):
        raise ValueError("sj_start must be positive")
    k = len(y)
    raw_he, raw_dl = _moment_estimates(y, v)
    tau2 = _tau2_value(y, v, method, sj_start)
    unconstrained = {"HE": raw_he, "DL": raw_dl}.get(method, tau2)
    mu, total, _q = _gls(y, v, tau2)
    q0 = _gls(y, v, 0.0)[2]
    s2 = _typical_variance(v)
    notes: list[str] = []
    if tau2 == 0.0:
        notes.append("tau^2 estimate at zero: the studies agree within their variances")
    if k == 2:
        notes.append("two studies: tau^2 is essentially unidentified")
    return Tau2Estimate(
        method=method,
        k=k,
        tau2=tau2,
        tau2_unconstrained=unconstrained,
        tau=math.sqrt(tau2),
        mean=mu,
        mean_se=1.0 / math.sqrt(total),
        tau2_se=_tau2_standard_error(v, tau2, method),
        q=q0,
        q_p_value=float(ChiSquare(k - 1).sf(q0)),
        typical_variance=s2,
        i2=tau2 / (tau2 + s2),
        h2=(tau2 + s2) / s2,
        notes=tuple(notes),
    )


@_equation("EQ-MEAS-INT-030")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Sections 2.4 and 3.3, Amount of heterogeneity",
    review="locator_checked",
    relation="background",
    note=(
        "Lists overlapping heterogeneity estimators and describes comparing "
        "method choices. The six-estimate bundle and its algorithms are local."
    ),
)
@_scientific_method(
    "uncertis.tau2_estimates", operation="stats.inference.heterogeneity_variance"
)
def tau2_estimates(
    effects: Sequence[float], variances: Sequence[float]
) -> tuple[Tau2Estimate, ...]:
    """Return the six estimates side by side.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.

    Returns:
        The estimates in the order ``HE``, ``DL``, ``SJ``, ``PM``, ``ML``,
        ``REML``.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-INT-030].

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4).

    """
    return tuple(tau2_estimate(effects, variances, method=m) for m in _METHODS)


# ------------------------------------------------------ interval of tau^2


@dataclass(frozen=True)
class HeterogeneityInterval:
    """Q-profile interval of ``tau^2`` with the matching ``I^2`` and ``H^2``.

    Attributes:
        estimate: The point estimate (REML unless another method is given).
        interval: The Q-profile interval of ``tau^2`` with its details.
        typical_variance: ``s^2`` used for the conversions.
        i2_lower: ``tau2_lower / (tau2_lower + s^2)``.
        i2_upper: Upper limit of ``I^2``.
        h2_lower: ``(tau2_lower + s^2) / s^2``.
        h2_upper: Upper limit of ``H^2``.

    References:
        [EQ-MEAS-INT-031], [REF-VIECHTBAUER-2010].

    """

    estimate: Tau2Estimate
    interval: TauSquaredInterval
    typical_variance: float
    i2_lower: float
    i2_upper: float
    h2_lower: float
    h2_upper: float


@_equation("EQ-MEAS-INT-031")
@_source("REF-HIGGINS-THOMPSON-2002", where=None, relation="background")
@_source("REF-PAULE-MANDEL-1982", where=None, relation="background")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Sections 2.4 and 3.4, BCG random-effects example, p. 14",
    review="locator_checked",
    relation="background",
    note=(
        "Shows the heterogeneity interval returned by confint and cites the "
        "original interval method. It provides a numerical example and no "
        "inversion formula."
    ),
)
@_scientific_method(
    "uncertis.heterogeneity_interval",
    operation="measurement.comparison.between_study_heterogeneity",
)
def heterogeneity_interval(
    effects: Sequence[float],
    variances: Sequence[float],
    *,
    level: float = 0.95,
    method: Tau2Method = "REML",
) -> HeterogeneityInterval:
    """Link the Q-profile interval of ``tau^2`` to the random-effects model.

    The generalized Cochran statistic ``Q(tau^2)`` of the model is chi-square
    on ``k - 1`` degrees of freedom at the true ``tau^2``, which is the
    construction of :func:`uncertis.measurement.tau2_q_profile_interval` with
    the standard errors of the studies as stated uncertainties. The limits
    are mapped to ``I^2 = tau^2 / (tau^2 + s^2)`` and
    ``H^2 = (tau^2 + s^2) / s^2``, both increasing in ``tau^2``.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        level: Coverage probability of the interval.
        method: Estimator of the point estimate shown beside the interval.

    Returns:
        The point estimate, the interval and the converted limits.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-INT-031].

    References:
        [REF-VIECHTBAUER-2010] (Section 3.4, the interval of the BCG
        example), [REF-PAULE-MANDEL-1982],
        [REF-HIGGINS-THOMPSON-2002].

    """
    y, v = _checked(effects, variances)
    est = tau2_estimate(y, v, method=method)
    interval = tau2_q_profile_interval(y, [math.sqrt(s) for s in v], level=level)
    s2 = est.typical_variance
    lo, hi = interval.tau2_lower, interval.tau2_upper
    return HeterogeneityInterval(
        estimate=est,
        interval=interval,
        typical_variance=s2,
        i2_lower=lo / (lo + s2),
        i2_upper=hi / (hi + s2),
        h2_lower=(lo + s2) / s2,
        h2_upper=(hi + s2) / s2,
    )


# ------------------------------------------------------ permutation tests


@dataclass(frozen=True)
class PermutationTest:
    """Result of a permutation test in the meta-analysis model.

    Attributes:
        statistic_name: ``"z"`` (mean, random signs) or ``"QM"`` (moderators,
            random row order).
        statistic: Observed value.
        p_value: Share of permutations whose statistic is at least as extreme
            as the observed one in absolute value (``|z|`` or ``QM``), ties
            counted at a relative ``1e-9``. When sampled, the observed
            arrangement is counted once among the ``iterations + 1``.
        p_value_double_tail: Twice the smaller one-sided share, capped at
            one; ``None`` for an omnibus test of several coefficients.
        permutations: Number of arrangements used (all of them when exact).
        exact: Whether all arrangements were enumerated.
        method: Estimator of ``tau^2`` refitted for every arrangement.
        seed: Seed of a sampled test; ``None`` when exact.

    References:
        [EQ-MEAS-INT-032], [REF-VIECHTBAUER-2010].

    """

    statistic_name: str
    statistic: float
    p_value: float
    p_value_double_tail: float | None
    permutations: int
    exact: bool
    method: str
    seed: int | None


@_equation("EQ-MEAS-INT-032")
def _z_of(y: Sequence[float], v: Sequence[float], method: Tau2Method) -> float:
    """Return the Wald ``z`` of the pooled mean at the estimated ``tau^2``.

    Args:
        y: Study effects.
        v: Sampling variances.
        method: Estimator of ``tau^2``.

    Returns:
        ``mu_w / sqrt(1 / sum w)``.

    References:
        [EQ-MEAS-INT-032].

    """
    mu, total, _q = _gls(y, v, _tau2_value(y, v, method))
    return mu * math.sqrt(total)


@_equation("EQ-MEAS-INT-032")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 3.5, Permutation tests, p. 35",
    review="equation_read",
    relation="background",
    note=(
        "Describes refitting after permuting outcome signs and counting extreme "
        "statistics, with an exact intercept-only example."
    ),
)
@_scientific_method(
    "uncertis.sign_permutation_test", operation="stats.inference.permutation_test"
)
def sign_permutation_test(
    effects: Sequence[float],
    variances: Sequence[float],
    *,
    method: Tau2Method = "REML",
    max_enumeration: int = 2**15,
    iterations: int | None = None,
    seed: int | RandomStream | None = 0,
) -> PermutationTest:
    """Test that the average effect is zero by permuting the signs.

    Under the null hypothesis that the effects are symmetric about zero, the
    sign vector of ``(y_i)`` is exchangeable, so the law of the statistic
    ``z = mu_w / se`` (``tau^2`` re-estimated for every arrangement) over the
    ``2^k`` sign vectors is a reference law with no normality assumption.
    Reversing all signs only changes the sign of ``z``, so the enumeration
    fits ``2^(k-1)`` arrangements and doubles the counts; this is derived
    here. Without ``iterations`` the enumeration is exact and refused above
    ``max_enumeration`` arrangements; with ``iterations`` random sign vectors
    are drawn from the seeded stream.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        method: Estimator of ``tau^2`` refitted for every arrangement.
        max_enumeration: Largest number of fitted arrangements of an exact
            test (``2^(k-1)``).
        iterations: Number of random sign vectors, or ``None`` for the exact
            test.
        seed: Integer seed or stream of a sampled test.

    Returns:
        The test.

    Raises:
        ValueError: If the inputs are invalid, ``iterations`` is not
            positive, or the exact test would exceed ``max_enumeration``.

    Equation:
        [EQ-MEAS-INT-032].

    References:
        [REF-VIECHTBAUER-2010] (Section 3.5, the exact test of the BCG
        example; the enumeration is derived here).

    """
    integer_at_least(max_enumeration, "max_enumeration", 0)
    check_seed(seed)
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    y, v = _checked(effects, variances)
    k = len(y)
    observed = _z_of(y, v, method)
    cut = abs(observed) * (1.0 - _TIE)
    if iterations is None:
        total = 2 ** (k - 1)
        if total > max_enumeration:
            raise ValueError(
                f"the exact test needs {total} fits; raise max_enumeration or "
                "pass iterations for a sampled test"
            )
        extreme = upper = lower = 0
        slack = abs(observed) * _TIE
        for signs in itertools.product((1.0, -1.0), repeat=k - 1):
            flipped = [y[0]] + [s * a for s, a in zip(signs, y[1:], strict=True)]
            z = _z_of(flipped, v, method)
            for value in (z, -z):
                extreme += abs(value) >= cut
                upper += value >= observed - slack
                lower += value <= observed + slack
        n = 2 * total
        return PermutationTest(
            "z",
            observed,
            extreme / n,
            min(1.0, 2.0 * min(upper, lower) / n),
            n,
            True,
            method,
            None,
        )
    if iterations < 1:
        raise ValueError("iterations must be positive")
    stream = resolve_stream(seed)
    rng = stream.generator()
    extreme = 1
    upper = lower = 1
    for _ in range(iterations):
        z = _z_of([a if rng.random() < 0.5 else -a for a in y], v, method)
        if abs(z) >= cut:
            extreme += 1
        if z >= observed - abs(observed) * _TIE:
            upper += 1
        if z <= observed + abs(observed) * _TIE:
            lower += 1
    n = iterations + 1
    return PermutationTest(
        "z",
        observed,
        extreme / n,
        min(1.0, 2.0 * min(upper, lower) / n),
        n,
        False,
        method,
        stream.integer_seed(),
    )


@_equation("EQ-MEAS-INT-032")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 3.5, Permutation tests, pp. 35-36",
    review="equation_read",
    relation="background",
    note=(
        "Specifies permuting design rows, refitting and comparing coefficient "
        "and omnibus statistics. The implementation selects its own "
        "sampled-permutation correction."
    ),
)
@_scientific_method(
    "uncertis.moderator_permutation_test", operation="stats.inference.permutation_test"
)
def moderator_permutation_test(
    effects: Sequence[float],
    variances: Sequence[float],
    moderators: Sequence[Sequence[float]],
    *,
    method: Literal["FE", "DL", "ML", "REML"] = "REML",
    tested: Sequence[int] | None = None,
    max_enumeration: int = 50_000,
    iterations: int | None = None,
    seed: int | RandomStream | None = 0,
) -> PermutationTest:
    """Test moderators of the mixed-effects model by permuting design rows.

    Under the null hypothesis that the tested coefficients are zero the rows
    of the moderator columns are exchangeable with respect to the pairs
    ``(y_i, v_i)``. The statistic is the omnibus ``QM`` of
    :func:`uncertis.measurement.meta_regression` (for one coefficient
    ``QM = z^2``) with ``tau^2`` re-estimated for every arrangement. The exact
    test enumerates all ``k!`` orders (duplicates counted, so ties among
    moderator values need no special care); it is refused above
    ``max_enumeration``. With ``iterations`` random orders are drawn from the
    seeded stream.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        moderators: Moderator columns, each of length ``k``.
        method: Estimator of ``tau^2``; the estimators of
            :func:`uncertis.measurement.meta_regression`.
        tested: Zero-based coefficient indices of the omnibus statistic
            (the intercept is index 0); all moderators by default.
        max_enumeration: Largest number of orders of an exact test.
        iterations: Number of random orders, or ``None`` for the exact test.
        seed: Integer seed or stream of a sampled test.

    Returns:
        The test.

    Raises:
        ValueError: If the inputs are invalid, ``iterations`` is not
            positive or the exact test would exceed ``max_enumeration``.

    Equation:
        [EQ-MEAS-INT-032].

    References:
        [REF-VIECHTBAUER-2010] (Section 3.5, the permutation test of the
        BCG example; the enumeration is derived here).

    """
    integer_at_least(max_enumeration, "max_enumeration", 0)
    check_seed(seed)
    y, v = _checked(effects, variances)
    k = len(y)
    cols = [[require_finite_real(a, name="moderator") for a in c] for c in moderators]
    if not cols or any(len(c) != k for c in cols):
        raise ValueError("every moderator must have one value per study")
    idx = None if tested is None else tuple(int(i) for i in tested)

    def fit(order: Sequence[int]) -> tuple[float, float | None]:
        """Fit the model with the moderator rows in one order.

        Args:
            order: Row order applied to every moderator column.

        Returns:
            ``(QM, z)`` with ``z`` the statistic of the single tested
            coefficient or ``None``.

        References:
            [EQ-MEAS-INT-032].

        """
        res = meta_regression(
            y,
            v,
            [[c[i] for i in order] for c in cols],
            method=method,
            tested=idx,
        )
        z = res.statistics[res.tested[0]] if len(res.tested) == 1 else None
        return res.qm, z

    obs_qm, obs_z = fit(range(k))
    qm_cut = obs_qm * (1.0 - _TIE)
    single = obs_z is not None
    counts = [0, 0, 0]  # QM extreme, z upper, z lower
    n = 0

    def count(order: Sequence[int]) -> None:
        """Add one arrangement to the counts.

        Args:
            order: Row order.

        References:
            [EQ-MEAS-INT-032].

        """
        nonlocal n
        qm, z = fit(order)
        n += 1
        if qm >= qm_cut:
            counts[0] += 1
        if single and z is not None and obs_z is not None:
            if z >= obs_z - abs(obs_z) * _TIE:
                counts[1] += 1
            if z <= obs_z + abs(obs_z) * _TIE:
                counts[2] += 1

    if iterations is None:
        if math.factorial(k) > max_enumeration:
            raise ValueError(
                f"the exact test needs {math.factorial(k)} fits; raise "
                "max_enumeration or pass iterations for a sampled test"
            )
        for order in itertools.permutations(range(k)):
            count(order)
        exact, seed_used, extra = True, None, 0
    else:
        if iterations < 1:
            raise ValueError("iterations must be positive")
        stream = resolve_stream(seed)
        rng = stream.generator()
        order_list = list(range(k))
        for _ in range(iterations):
            rng.shuffle(order_list)
            count(order_list)
        exact, seed_used, extra = False, stream.integer_seed(), 1
    total = n + extra
    double = (
        min(1.0, 2.0 * min(counts[1] + extra, counts[2] + extra) / total)
        if single
        else None
    )
    return PermutationTest(
        "QM",
        obs_qm,
        (counts[0] + extra) / total,
        double,
        total,
        exact,
        method,
        seed_used,
    )
