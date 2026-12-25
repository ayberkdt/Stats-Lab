"""Hunter-Schmidt and empirical-Bayes heterogeneity, profile-likelihood interval.

This module extends :mod:`uncertis.measurement.comparison.meta_heterogeneity` (which is
not changed) with three further results for the random-effects model
``y_i = mu + u_i + e_i``, ``u_i ~ N(0, tau^2)``, ``e_i ~ N(0, v_i)``:

- the Hunter-Schmidt estimator ``HS`` and its ``k``-corrected form ``HSk``,
  closed forms of the generalized statistic at the weights ``1 / v_i``
  [EQ-MEAS-INT-040];
- the empirical-Bayes estimator ``EB``, the fixed point of the scoring step
  ``tau^2 <- tau^2 + (k Q(tau^2) / (k - 1) - k) / sum w`` [EQ-MEAS-INT-040];
- the profile-likelihood confidence interval of ``tau^2`` under maximum
  likelihood and restricted maximum likelihood, the set of ``tau^2 >= 0``
  whose twice log-likelihood drop from the maximum is at most the
  chi-square(1) quantile [EQ-MEAS-INT-041].

The formulas of ``HS``, ``HSk`` and ``EB`` and of their standard errors are
those of the R source of metafor 5.2-1 [REF-METAFOR-SOURCE-5-2-1]
(``rma.uni.R``, lines 1467-1485, 1787-1830 and 1922-1944 of the local copy),
specialised to an intercept-only model (``p = 1``). The profile-likelihood
interval is derived here and checked in the tests by a dense grid of the
profile and by seeded coverage simulation.

References:
    [REF-METAFOR-SOURCE-5-2-1], [REF-VIECHTBAUER-2010].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least
from uncertis.measurement.comparison.meta_heterogeneity import (
    _checked,
    _gls,
    _likelihood_maximum,
    _log_criterion,
    _moment_estimates,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import ChiSquare

__all__ = [
    "HsEbEstimate",
    "ProfileLikelihoodInterval",
    "tau2_hs_eb",
    "tau2_profile_likelihood_interval",
]

HsEbMethod = Literal["HS", "HSk", "EB"]


@dataclass(frozen=True)
class HsEbEstimate:
    """A Hunter-Schmidt or empirical-Bayes estimate of ``tau^2``.

    Attributes:
        method: ``"HS"``, ``"HSk"`` or ``"EB"``.
        k: Number of studies.
        tau2: Estimate, truncated at zero.
        tau2_unconstrained: ``HS`` and ``HSk`` before truncation; equal to
            ``tau2`` for ``EB``, whose iteration stays in ``tau^2 >= 0``.
        tau: ``sqrt(tau2)``.
        mean: Pooled effect at the weights ``1 / (v_i + tau2)``.
        mean_se: ``1 / sqrt(sum w)``.
        tau2_se: Standard error of ``tau2`` printed by the source.
        iterations: Number of scoring steps (``0`` for ``HS`` and ``HSk``).
        notes: Remarks that belong next to the number.

    References:
        [EQ-MEAS-INT-040], [REF-METAFOR-SOURCE-5-2-1].

    """

    method: str
    k: int
    tau2: float
    tau2_unconstrained: float
    tau: float
    mean: float
    mean_se: float
    tau2_se: float
    iterations: int
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-040")
def _trace_p_terms(v: Sequence[float]) -> tuple[float, float, float]:
    """Return ``S1``, ``tr P`` and ``tr P^2`` at the weights ``1 / v_i``.

    Args:
        v: Sampling variances.

    Returns:
        ``(S1, tr P, tr P^2)`` with ``P = W - W 1 1' W / S1``,
        ``tr P = S1 - S2 / S1`` and
        ``tr P^2 = S2 - 2 S3 / S1 + (S2 / S1)^2`` where ``S_j = sum w^j``.

    References:
        [EQ-MEAS-INT-040].

    """
    w = [1.0 / s for s in v]
    s1 = math.fsum(w)
    s2 = math.fsum(a * a for a in w)
    s3 = math.fsum(a**3 for a in w)
    return s1, s1 - s2 / s1, s2 - 2.0 * s3 / s1 + (s2 / s1) ** 2


@_equation("EQ-MEAS-INT-040")
@_source("REF-METAFOR-SOURCE-5-2-1", where=None, relation="background")
def _empirical_bayes(
    y: Sequence[float],
    v: Sequence[float],
    threshold: float,
    max_iterations: int,
) -> tuple[float, int]:
    """Iterate the empirical-Bayes scoring step to its fixed point.

    Args:
        y: Study effects.
        v: Sampling variances.
        threshold: Stop when the change of ``tau^2`` is at most this.
        max_iterations: Maximum number of steps.

    Returns:
        ``(tau2, iterations)``.

    Raises:
        ValueError: If the iteration does not converge.

    References:
        [EQ-MEAS-INT-040], [REF-METAFOR-SOURCE-5-2-1] (`rma.uni.R`, lines
        1787-1830, step at 1819-1821: start at ``max(0, HE)``, step
        ``(k Q / (k - 1) - k) / sum w``, halved while it would leave
        ``tau^2 >= 0``).

    """
    k = len(y)
    tau2 = max(0.0, _moment_estimates(y, v)[0])
    change = threshold + 1.0
    iterations = 0
    while change > threshold:
        iterations += 1
        old = tau2
        _mu, total, q = _gls(y, v, tau2)
        adj = (q * k / (k - 1) - k) / total
        while tau2 + adj < 0.0:
            adj /= 2.0
        tau2 += adj
        change = abs(old - tau2)
        if iterations > max_iterations:
            raise ValueError("the empirical-Bayes iteration did not converge")
    return tau2, iterations


@_equation("EQ-MEAS-INT-040")
@_source("REF-METAFOR-SOURCE-5-2-1", where=None, relation="background")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Sections 2.4 and 3.3, Amount of heterogeneity",
    review="locator_checked",
    relation="background",
    note=(
        "Identifies Hunter-Schmidt and empirical Bayes as available choices. "
        "The calculation and standard-error formulas are not derived in those "
        "sections."
    ),
)
@_scientific_method(
    "uncertis.tau2_hs_eb", operation="stats.inference.heterogeneity_variance"
)
def tau2_hs_eb(
    effects: Sequence[float],
    variances: Sequence[float],
    *,
    method: HsEbMethod = "HS",
    threshold: float = 1e-12,
    max_iterations: int = 1000,
) -> HsEbEstimate:
    """Estimate ``tau^2`` by the Hunter-Schmidt or empirical-Bayes method.

    With ``w_i = 1 / v_i``, ``S1 = sum w``, ``Q = sum w (y - mu_w)^2``
    (``= y' P y``) and ``Q(t)`` the same statistic at the weights
    ``1 / (v_i + t)``:

    - ``HS``: ``(Q - k) / S1``;
    - ``HSk``: ``(k Q / (k - 1) - k) / S1``;
    - ``EB``: the fixed point of ``t <- t + (k Q(t) / (k - 1) - k) / sum w(t)``
      from the start ``max(0, HE)``, that is the root of
      ``Q(t) = k - 1`` (the equation of the Paule-Mandel estimator) found by
      the scoring iteration of the source.

    ``HS`` and ``HSk`` are truncated at zero. With ``t`` the truncated
    estimate and ``P`` at the weights ``1 / v``, the standard error is
    ``sqrt(2 (k - 1) + 4 t tr P + 2 t^2 tr P^2) / S1`` for ``HS``,
    ``k / (k - 1)`` times that for ``HSk`` and ``sqrt(2 k^2 / (k - 1))
    / sum w(t)`` for ``EB``.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        method: ``"HS"``, ``"HSk"`` or ``"EB"``.
        threshold: Convergence threshold of ``EB``; the source uses ``1e-5``,
            a tighter default is used here.
        max_iterations: Maximum number of ``EB`` steps.

    Returns:
        The estimate with the pooled mean and the standard error.

    Raises:
        ValueError: If the inputs are invalid, ``method`` is unknown,
            ``threshold`` is not positive or ``EB`` does not converge.

    Equation:
        [EQ-MEAS-INT-040].

    References:
        [REF-METAFOR-SOURCE-5-2-1] (`rma.uni.R`, lines 1467-1485 for ``HS``
        and ``HSk``, 1787-1830 for ``EB``, 1922-1925 and 1940-1944 for the
        standard errors), [REF-VIECHTBAUER-2010] (Section 2.4 names the
        estimators).

    """
    integer_at_least(max_iterations, "max_iterations", 0)
    if method not in ("HS", "HSk", "EB"):
        raise ValueError("method must be one of ('HS', 'HSk', 'EB')")
    if not require_finite_real(threshold, name="threshold") > 0.0:
        raise ValueError("threshold must be positive")
    y, v = _checked(effects, variances)
    k = len(y)
    s1, tr_p, tr_p2 = _trace_p_terms(v)
    q0 = _gls(y, v, 0.0)[2]
    iterations = 0
    if method == "EB":
        tau2, iterations = _empirical_bayes(y, v, threshold, max_iterations)
        raw = tau2
    else:
        factor = 1.0 if method == "HS" else k / (k - 1)
        raw = (factor * q0 - k) / s1
        tau2 = max(0.0, raw)
    mu, total, _q = _gls(y, v, tau2)
    if method == "EB":
        se = math.sqrt(2.0 * k * k / (k - 1)) / total
    else:
        base = math.sqrt(2.0 * (k - 1) + 4.0 * tau2 * tr_p + 2.0 * tau2**2 * tr_p2) / s1
        se = base if method == "HS" else k / (k - 1) * base
    notes: list[str] = []
    if tau2 == 0.0:
        notes.append("tau^2 estimate at zero: the studies agree within their variances")
    if k == 2:
        notes.append("two studies: tau^2 is essentially unidentified")
    return HsEbEstimate(
        method=method,
        k=k,
        tau2=tau2,
        tau2_unconstrained=raw,
        tau=math.sqrt(tau2),
        mean=mu,
        mean_se=1.0 / math.sqrt(total),
        tau2_se=se,
        iterations=iterations,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class ProfileLikelihoodInterval:
    """Profile-likelihood confidence interval of ``tau^2``.

    Attributes:
        restricted: ``True`` for REML, ``False`` for ML.
        level: Nominal coverage.
        tau2_hat: The (restricted) maximum-likelihood estimate.
        lower: Lower limit; ``0`` when ``tau^2 = 0`` is inside the set.
        upper: Upper limit.
        critical_value: Chi-square(1) quantile at ``level``.
        lower_at_boundary: Whether the lower limit is the boundary ``0``.
        pieces: The disjoint intervals whose union is the set; one piece
            unless the profile is not unimodal.
        notes: Remarks that belong next to the numbers.

    References:
        [EQ-MEAS-INT-041].

    """

    restricted: bool
    level: float
    tau2_hat: float
    lower: float
    upper: float
    critical_value: float
    lower_at_boundary: bool
    pieces: tuple[tuple[float, float], ...]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-030")
@_equation("EQ-MEAS-INT-041")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 2.4",
    review="pending",
    relation="background",
    note=(
        "The article's heterogeneity interval is referred to Viechtbauer "
        "(2007a), and its likelihood-ratio discussion concerns the null test. "
        "No implemented profile-drop interval was located."
    ),
)
@_scientific_method(
    "uncertis.tau2_profile_likelihood_interval",
    operation="stats.inference.heterogeneity_interval",
)
def tau2_profile_likelihood_interval(
    effects: Sequence[float],
    variances: Sequence[float],
    *,
    level: float = 0.95,
    restricted: bool = True,
) -> ProfileLikelihoodInterval:
    """Return the profile-likelihood confidence interval of ``tau^2``.

    With ``l(t)`` the profile (restricted) log-likelihood and ``t_hat`` its
    maximizer over ``t >= 0``, the set is
    ``{t >= 0 : 2 (l(t_hat) - l(t)) <= chi^2_(level; 1)}``. The boundary is
    handled by clipping: when ``t = 0`` is in the set the lower limit is
    ``0``. The profile is scanned on a geometric grid and every crossing of
    the cut is refined by Brent's method, so a profile that is not unimodal
    is reported as several pieces; the limits are the outer ends.

    Args:
        effects: Study effects.
        variances: Sampling variances, positive.
        level: Nominal coverage probability, strictly between 0 and 1.
        restricted: ``True`` for REML, ``False`` for ML.

    Returns:
        The interval with its pieces.

    Raises:
        ValueError: If the inputs are invalid or ``level`` is not in (0, 1).

    Equation:
        [EQ-MEAS-INT-041].

    References:
        Derived here (inversion of the likelihood-ratio test); the
        likelihoods are those of [EQ-MEAS-INT-030] and the estimators named
        in [REF-VIECHTBAUER-2010] (Section 2.4).

    """
    y, v = _checked(effects, variances)
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must be in (0, 1)")
    cut = float(ChiSquare(1).quantile(p))
    t_hat = _likelihood_maximum(y, v, restricted)
    l_max = _log_criterion(y, v, t_hat, restricted)

    def gap(t: float) -> float:
        """Return twice the log-likelihood drop from the maximum minus the cut.

        Args:
            t: Between-study variance.

        Returns:
            ``2 (l(t_hat) - l(t)) - chi^2``, non-positive inside the set.

        References:
            [EQ-MEAS-INT-041].

        """
        return 2.0 * (l_max - _log_criterion(y, v, t, restricted)) - cut

    upper = max((max(y) - min(y)) ** 2 + max(v), 2.0 * t_hat)
    for _ in range(300):
        if gap(upper) > 0.0:
            break
        upper *= 2.0
    grid = [0.0] + [upper * 10.0 ** (-10.0 + 10.0 * i / 120.0) for i in range(121)]
    values = [gap(t) for t in grid]
    pieces: list[tuple[float, float]] = []
    start: float | None = 0.0 if values[0] <= 0.0 else None
    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        if (values[i] <= 0.0) == (values[i + 1] <= 0.0):
            continue
        root = float(brent_root(gap, a, b, tolerance=1e-14 * max(b, 1e-300)).root)
        if values[i] > 0.0:
            start = root
        else:
            if start is not None:
                pieces.append((start, root))
            start = None
    notes: list[str] = []
    if len(pieces) > 1:
        notes.append("the profile is not unimodal: the set has several pieces")
    if pieces[0][0] == 0.0:
        notes.append("the lower limit is the boundary tau^2 = 0")
    return ProfileLikelihoodInterval(
        restricted=restricted,
        level=p,
        tau2_hat=t_hat,
        lower=pieces[0][0],
        upper=pieces[-1][1],
        critical_value=cut,
        lower_at_boundary=pieces[0][0] == 0.0,
        pieces=tuple(pieces),
        notes=tuple(notes),
    )
