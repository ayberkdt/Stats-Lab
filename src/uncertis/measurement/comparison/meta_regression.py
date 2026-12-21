"""Mixed-effects meta-regression with moderators.

A set of ``k`` study effects ``y_i`` with known sampling variances ``v_i``
and moderators ``x_i1, ..., x_i(p-1)`` follows the mixed-effects model

    ``y_i = b_0 + b_1 x_i1 + ... + b_(p-1) x_i(p-1) + u_i + e_i``,

with ``u_i ~ N(0, tau^2)`` the residual heterogeneity and ``e_i ~
N(0, v_i)``. The model is fitted in two steps: ``tau^2`` is estimated
(moments of DerSimonian-Laird type, maximum likelihood or restricted
maximum likelihood), then the coefficients by weighted least squares with
weights ``1 / (v_i + tau^2)`` [EQ-MEAS-INT-021]. The module reports the
Wald tests of single coefficients, the omnibus test of a subset of
moderators (``QM``), the residual-heterogeneity test (``QE``), the
Knapp-Hartung adjustment (``t`` and ``F`` reference laws on ``k - p``
degrees of freedom) and predictions at new moderator values with their
interval and the interval of the true effect of a new study.

Not implemented here: multivariate and multilevel models, permutation
tests, profile-likelihood intervals for ``tau^2``, the Sidik-Jonkman,
Hunter-Schmidt, Hedges and empirical-Bayes estimators, a floor on the
Knapp-Hartung variance factor, and influence diagnostics.

References:
    [REF-VIECHTBAUER-2010], [REF-DERSIMONIAN-LAIRD-1986],
    [REF-KNAPP-HARTUNG-2003].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_probability
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.distributions import ChiSquare, FisherF, Normal, StudentT

__all__ = [
    "MetaPrediction",
    "MetaRegression",
    "log_risk_ratio_effects",
    "meta_regression",
]

_NORMAL = Normal(0.0, 1.0)
Method = Literal["FE", "DL", "ML", "REML"]
_METHODS = ("FE", "DL", "ML", "REML")


# --------------------------------------------------------------- helpers


@_source("REF-VIECHTBAUER-2010", where=None, relation="background")
def _finite(values: Sequence[float], name: str) -> list[float]:
    """Return a list of finite floats.

    Args:
        values: Sequence of numbers.
        name: Name for messages.

    Returns:
        The values as floats.

    Raises:
        ValueError: If a value is not a finite number.

    References:
        [REF-VIECHTBAUER-2010]. No mathematical equation is evaluated.

    """
    out: list[float] = []
    for v in values:
        if isinstance(v, bool):
            raise ValueError(f"{name} must be numeric")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite")
        out.append(f)
    return out


@_equation("EQ-MEAS-INT-021")
@_source("REF-VIECHTBAUER-2010", where="Section 2.4", relation="background")
def _gram(
    rows: list[list[float]], weights: list[float]
) -> tuple[tuple[tuple[float, ...], ...], list[list[float]]]:
    """Return ``(X' W X)^-1`` and the weighted design.

    Args:
        rows: Design matrix rows.
        weights: Positive weights.

    Returns:
        The inverse of the weighted Gram matrix and ``W X`` as rows.

    Raises:
        ValueError: If the weighted Gram matrix is singular.

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4). [EQ-MEAS-INT-021].

    """
    p = len(rows[0])
    gram = [
        [
            sum(w * r[i] * r[j] for r, w in zip(rows, weights, strict=True))
            for j in range(p)
        ]
        for i in range(p)
    ]
    try:
        inverse = inverse_spd(tuple(tuple(r) for r in gram))
    except ValueError as error:
        raise ValueError(
            "the design matrix is rank deficient for the weights"
        ) from error
    wx = [[w * v for v in r] for r, w in zip(rows, weights, strict=True)]
    return inverse, wx


@_equation("EQ-MEAS-INT-021")
@_source("REF-VIECHTBAUER-2010", where="Section 2.4", relation="background")
def _wls(
    rows: list[list[float]], y: list[float], weights: list[float]
) -> tuple[list[float], tuple[tuple[float, ...], ...], list[float]]:
    """Fit weighted least squares.

    Args:
        rows: Design matrix rows.
        y: Responses.
        weights: Positive weights.

    Returns:
        Coefficients, ``(X' W X)^-1`` and residuals.

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4). [EQ-MEAS-INT-021].

    """
    inverse, wx = _gram(rows, weights)
    p = len(rows[0])
    rhs = [sum(wx[i][j] * y[i] for i in range(len(y))) for j in range(p)]
    beta = [sum(inverse[a][b] * rhs[b] for b in range(p)) for a in range(p)]
    resid = [y[i] - sum(rows[i][j] * beta[j] for j in range(p)) for i in range(len(y))]
    return beta, inverse, resid


@_equation("EQ-MEAS-INT-021")
@_source("REF-VIECHTBAUER-2010", where="Section 2.4", relation="background")
def _trace_p(
    rows: list[list[float]],
    weights: list[float],
    inverse: tuple[tuple[float, ...], ...],
    power: int,
) -> float:
    """Return ``tr(P)`` or ``tr(P^2)`` for the projection ``P`` of the model.

    With ``P = W - W X (X' W X)^-1 X' W``,
    ``tr(P) = sum w - tr(A X' W^2 X)`` and
    ``tr(P^2) = sum w^2 - 2 tr(A X' W^3 X) + tr((A X' W^2 X)^2)``,
    ``A = (X' W X)^-1``.

    Args:
        rows: Design matrix rows.
        weights: Positive weights.
        inverse: ``(X' W X)^-1``.
        power: 1 or 2.

    Returns:
        The trace.

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4; the trace form is derived
        here). [EQ-MEAS-INT-021].

    """
    p = len(rows[0])

    def cross(k: int) -> list[list[float]]:
        """Return ``X' W^k X``.

        Args:
            k: Power of the weights.

        Returns:
            A ``p x p`` matrix.

        References:
            [REF-VIECHTBAUER-2010]. [EQ-MEAS-INT-021].

        """
        return [
            [
                sum(w**k * r[i] * r[j] for r, w in zip(rows, weights, strict=True))
                for j in range(p)
            ]
            for i in range(p)
        ]

    def tr_prod(m1: list[list[float]]) -> float:
        """Return ``tr(A M)`` for a ``p x p`` matrix.

        Args:
            m1: Matrix.

        Returns:
            The trace of the product with ``A``.

        References:
            [REF-VIECHTBAUER-2010]. [EQ-MEAS-INT-021].

        """
        return sum(inverse[i][j] * m1[j][i] for i in range(p) for j in range(p))

    if power == 1:
        return sum(weights) - tr_prod(cross(2))
    c2 = cross(2)
    ac2 = [
        [sum(inverse[i][t] * c2[t][j] for t in range(p)) for j in range(p)]
        for i in range(p)
    ]
    trace_sq = sum(ac2[i][j] * ac2[j][i] for i in range(p) for j in range(p))
    return sum(w * w for w in weights) - 2.0 * tr_prod(cross(3)) + trace_sq


@_equation("EQ-MEAS-INT-021")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
@_source("REF-VIECHTBAUER-2010", where="Section 2.4", relation="background")
def _estimate_tau2(
    rows: list[list[float]],
    y: list[float],
    v: list[float],
    method: Method,
) -> tuple[float, float | None, bool]:
    """Estimate the residual heterogeneity.

    The DerSimonian-Laird type estimator is
    ``max(0, (QE - (k - p)) / tr(P))`` with ``P`` at the weights ``1 / v``.
    Maximum likelihood and restricted maximum likelihood use Fisher scoring
    from the moment estimate, ``tau^2 <- tau^2 + (y' P^2 y - tr(P)) /
    tr(P^2)`` (restricted) and ``tau^2 <- tau^2 + (sum w^2 r^2 - sum w) /
    sum w^2`` (maximum likelihood), truncated at zero.

    Args:
        rows: Design matrix rows.
        y: Effects.
        v: Sampling variances.
        method: ``"FE"``, ``"DL"``, ``"ML"`` or ``"REML"``.

    Returns:
        ``tau^2``, its standard error from the inverse information
        (``None`` for ``"FE"`` and ``"DL"``) and whether the iteration
        converged.

    References:
        [REF-VIECHTBAUER-2010] (Section 2.4 names the estimators; the
        formulas are derived here). [REF-DERSIMONIAN-LAIRD-1986].
        [EQ-MEAS-INT-021].

    """
    k, p = len(y), len(rows[0])
    if method == "FE":
        return 0.0, None, True
    w0 = [1.0 / s for s in v]
    _, inv0, res0 = _wls(rows, y, w0)
    qe = sum(w * r * r for w, r in zip(w0, res0, strict=True))
    tau_dl = max(0.0, (qe - (k - p)) / _trace_p(rows, w0, inv0, 1))
    if method == "DL":
        return tau_dl, None, True
    tau = tau_dl
    converged = False
    for _ in range(500):
        w = [1.0 / (s + tau) for s in v]
        _, inv, res = _wls(rows, y, w)
        score_term = sum((wi * ri) ** 2 for wi, ri in zip(w, res, strict=True))
        if method == "REML":
            step = (score_term - _trace_p(rows, w, inv, 1)) / _trace_p(rows, w, inv, 2)
        else:
            step = (score_term - sum(w)) / sum(wi * wi for wi in w)
        new = max(0.0, tau + step)
        if abs(new - tau) < 1e-12 * max(1.0, tau):
            tau = new
            converged = True
            break
        tau = new
    w = [1.0 / (s + tau) for s in v]
    _, inv, _ = _wls(rows, y, w)
    info = _trace_p(rows, w, inv, 2) if method == "REML" else sum(wi * wi for wi in w)
    return tau, math.sqrt(2.0 / info), converged


# ------------------------------------------------------ result types


@dataclass(frozen=True)
class MetaPrediction:
    """Prediction of the average true effect at new moderator values.

    Attributes:
        prediction: Predicted average effect ``x' b``.
        standard_error: Standard error of the prediction.
        interval: Confidence interval of the average effect.
        credibility: Interval of the true effect of a new study, from
            ``sqrt(tau^2 + se^2)`` with ``tau^2`` taken as known.

    References:
        [REF-VIECHTBAUER-2010]. [EQ-MEAS-INT-021].

    """

    prediction: float
    standard_error: float
    interval: tuple[float, float]
    credibility: tuple[float, float]


@dataclass(frozen=True)
class MetaRegression:
    """Fitted mixed-effects meta-regression.

    Attributes:
        method: Estimator of ``tau^2``.
        knapp_hartung: Whether the Knapp-Hartung adjustment is applied.
        k: Number of studies.
        p: Number of coefficients.
        names: Coefficient names.
        coefficients: Estimates ``b``.
        standard_errors: Standard errors (adjusted when Knapp-Hartung).
        statistics: ``z`` (or ``t`` under Knapp-Hartung) statistics.
        p_values: Two-sided p-values.
        ci_lower: Lower confidence limits.
        ci_upper: Upper confidence limits.
        level: Confidence level.
        covariance: Covariance matrix of ``b`` (adjusted when
            Knapp-Hartung).
        tau2: Residual heterogeneity.
        tau2_se: Standard error of ``tau2`` from the inverse information
            (``None`` for ``"FE"`` and ``"DL"``).
        qe: Residual-heterogeneity statistic at the weights ``1 / v``.
        qe_df: Its degrees of freedom ``k - p``.
        qe_p_value: Its chi-square p-value.
        qm: Omnibus statistic of the tested coefficients.
        qm_df: Number of tested coefficients ``m``.
        qm_p_value: Chi-square p-value, or the ``F`` p-value of ``QM / m``
            on ``(m, k - p)`` degrees of freedom under Knapp-Hartung.
        tested: Zero-based indices of the tested coefficients.
        variance_factor: The Knapp-Hartung factor
            ``sum w r^2 / (k - p)`` (``1`` without the adjustment).
        converged: Whether the Fisher-scoring iteration converged.
        notes: Remarks.

    References:
        [REF-VIECHTBAUER-2010]. [EQ-MEAS-INT-021].

    """

    method: str
    knapp_hartung: bool
    k: int
    p: int
    names: tuple[str, ...]
    coefficients: tuple[float, ...]
    standard_errors: tuple[float, ...]
    statistics: tuple[float, ...]
    p_values: tuple[float, ...]
    ci_lower: tuple[float, ...]
    ci_upper: tuple[float, ...]
    level: float
    covariance: tuple[tuple[float, ...], ...]
    tau2: float
    tau2_se: float | None
    qe: float
    qe_df: int
    qe_p_value: float
    qm: float
    qm_df: int
    qm_p_value: float
    tested: tuple[int, ...]
    variance_factor: float
    converged: bool
    notes: tuple[str, ...]

    @_equation("EQ-MEAS-INT-021")
    @_source(
        "REF-VIECHTBAUER-2010",
        where="Sections 2.4, 3.1, 3.3 and 3.4",
        relation="background",
    )
    def predict(
        self, new_row: Sequence[float], *, level: float | None = None
    ) -> MetaPrediction:
        """Predict the average effect at one row of the design.

        Args:
            new_row: Values of the ``p`` design columns, including the
                intercept column ``1`` when the model has one.
            level: Confidence level; the fit's level when omitted.

        Returns:
            The prediction, its interval and the credibility interval.

        Raises:
            ValueError: If the row has the wrong length or non-finite
                entries.

        Equation:
            [EQ-MEAS-INT-021].

        References:
            [REF-VIECHTBAUER-2010] (the ``predict`` example of
            Section 3.4).

        """
        row = _finite(new_row, "new_row")
        if len(row) != self.p:
            raise ValueError("new_row must have one value per coefficient")
        conf = self.level if level is None else require_probability(level)
        pred = sum(c * x for c, x in zip(self.coefficients, row, strict=True))
        var = sum(
            row[i] * self.covariance[i][j] * row[j]
            for i in range(self.p)
            for j in range(self.p)
        )
        se = math.sqrt(max(var, 0.0))
        crit = _critical(self.knapp_hartung, self.k - self.p, conf)
        half = crit * se
        half_cr = crit * math.sqrt(self.tau2 + var)
        return MetaPrediction(
            prediction=pred,
            standard_error=se,
            interval=(pred - half, pred + half),
            credibility=(pred - half_cr, pred + half_cr),
        )


@_equation("EQ-MEAS-INT-021")
@_source("REF-VIECHTBAUER-2010", where="Section 3.3", relation="background")
def _critical(knha: bool, dof: int, level: float) -> float:
    """Return the two-sided critical value of the reference law.

    Args:
        knha: Whether the ``t`` law of Knapp-Hartung applies.
        dof: Degrees of freedom ``k - p`` for the ``t`` law.
        level: Confidence level.

    Returns:
        The normal or ``t`` quantile at ``(1 + level) / 2``.

    References:
        [REF-VIECHTBAUER-2010] (Section 3.3). [EQ-MEAS-INT-021].

    """
    q = 0.5 + level / 2.0
    if knha:
        return float(StudentT(dof).quantile(q))
    return float(_NORMAL.quantile(q))


@_equation("EQ-MEAS-INT-021")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
@_source("REF-KNAPP-HARTUNG-2003", where=None, relation="background")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Sections 2.3-2.4 and 3.3-3.4, mixed-effects model",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the mixed-effects model, inverse-total-variance weights, "
        "estimator choices and a fitted example. Numerical and fallback details "
        "are local."
    ),
)
@_scientific_method(
    "uncertis.meta_regression", operation="measurement.meta.meta_regression_fit"
)
def meta_regression(
    effects: Sequence[float],
    variances: Sequence[float],
    moderators: Sequence[Sequence[float]] = (),
    *,
    method: Method = "REML",
    knapp_hartung: bool = False,
    intercept: bool = True,
    level: float = 0.95,
    tested: Sequence[int] | None = None,
    names: Sequence[str] | None = None,
    tau2: float | None = None,
) -> MetaRegression:
    """Fit a mixed-effects meta-regression.

    ``tau^2`` comes from ``method`` (``"FE"`` fixes it at zero), the
    coefficients from weighted least squares with weights
    ``1 / (v_i + tau^2)`` and covariance ``(X' W X)^-1``. ``QE`` is the
    weighted residual sum of squares at the weights ``1 / v_i`` with
    ``k - p`` degrees of freedom. ``QM = b_t' V_t^-1 b_t`` tests the
    coefficients ``tested`` (all but the intercept by default, all of them
    without an intercept) against a chi-square law on ``m`` degrees of
    freedom. The Knapp-Hartung adjustment multiplies the covariance by
    ``q = sum w_i r_i^2 / (k - p)`` (residuals at the fitted weights), uses
    ``t`` on ``k - p`` degrees of freedom for single coefficients and
    ``F = QM / m`` on ``(m, k - p)`` for the omnibus test; it is applied
    without a floor at one.

    Args:
        effects: Study effects ``y_i``.
        variances: Sampling variances ``v_i``, positive.
        moderators: Moderator columns, each of length ``k``.
        method: ``"FE"``, ``"DL"``, ``"ML"`` or ``"REML"``.
        knapp_hartung: Apply the Knapp-Hartung adjustment.
        intercept: Include an intercept column first.
        level: Confidence level of the intervals.
        tested: Zero-based coefficient indices of the omnibus test; when
            omitted all but the intercept, and for an intercept-only model
            no test is made (``qm`` and its p-value are ``nan``, ``m = 0``).
        names: Coefficient names; defaults to ``intrcpt``, ``mod1``, ...
        tau2: A fixed value of ``tau^2`` (non-negative); then no estimate
            is made, ``method`` only labels the fit and no standard error
            of ``tau^2`` is given.

    Returns:
        The fit.

    Raises:
        ValueError: If the inputs are inconsistent, ``k <= p``, the design
            is rank deficient or ``method`` is unknown.

    Equation:
        [EQ-MEAS-INT-021].

    References:
        [REF-VIECHTBAUER-2010] (Sections 2.4, 3.3, 3.4),
        [REF-KNAPP-HARTUNG-2003] (not read), [REF-DERSIMONIAN-LAIRD-1986].

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    conf = require_probability(level, name="level")
    y = _finite(effects, "effects")
    v = _finite(variances, "variances")
    k = len(y)
    if len(v) != k:
        raise ValueError("effects and variances must have the same length")
    if any(s <= 0.0 for s in v):
        raise ValueError("variances must be positive")
    columns = [_finite(c, "moderator") for c in moderators]
    if any(len(c) != k for c in columns):
        raise ValueError("every moderator must have one value per study")
    rows = [([1.0] if intercept else []) + [c[i] for c in columns] for i in range(k)]
    p = len(rows[0]) if rows else 0
    if p == 0:
        raise ValueError("the model needs an intercept or a moderator")
    if k <= p:
        raise ValueError("need more studies than coefficients")
    default_names = (["intrcpt"] if intercept else []) + [
        f"mod{j + 1}" for j in range(len(columns))
    ]
    labels = tuple(default_names if names is None else names)
    if len(labels) != p:
        raise ValueError("names must have one entry per coefficient")
    if tested is None:
        idx = tuple(range(1 if intercept else 0, p))
    else:
        idx = tuple(int(i) for i in tested)
    if tested is not None and not idx:
        raise ValueError("tested must name at least one coefficient")
    if any(not 0 <= i < p for i in idx) or len(set(idx)) != len(idx):
        raise ValueError("tested must name distinct coefficients")

    if tau2 is None:
        tau2_hat, tau2_se, converged = _estimate_tau2(rows, y, v, method)
    else:
        tau2_hat = float(tau2)
        if not math.isfinite(tau2_hat) or tau2_hat < 0.0:
            raise ValueError("tau2 must be finite and non-negative")
        tau2_se, converged = None, True
    tau2 = tau2_hat
    w = [1.0 / (s + tau2) for s in v]
    beta, inv, resid = _wls(rows, y, w)
    w0 = [1.0 / s for s in v]
    _, _, res0 = _wls(rows, y, w0)
    qe = sum(wi * r * r for wi, r in zip(w0, res0, strict=True))
    dof = k - p
    factor = 1.0
    if knapp_hartung and method != "FE":
        factor = sum(wi * r * r for wi, r in zip(w, resid, strict=True)) / dof
    elif knapp_hartung:
        factor = qe / dof
    cov = tuple(tuple(factor * x for x in row) for row in inv)
    se = tuple(math.sqrt(cov[i][i]) for i in range(p))
    stat = tuple(b / s for b, s in zip(beta, se, strict=True))
    if knapp_hartung:
        t_law = StudentT(dof)
        pvals = tuple(2.0 * float(t_law.sf(abs(s))) for s in stat)
    else:
        pvals = tuple(2.0 * float(_NORMAL.sf(abs(s))) for s in stat)
    crit = _critical(knapp_hartung, dof, conf)
    lower = tuple(b - crit * s for b, s in zip(beta, se, strict=True))
    upper = tuple(b + crit * s for b, s in zip(beta, se, strict=True))
    m = len(idx)
    qm = math.nan
    qm_p = math.nan
    if m:
        sub = tuple(tuple(cov[i][j] for j in idx) for i in idx)
        sub_inv = inverse_spd(sub)
        bt = [beta[i] for i in idx]
        qm = sum(bt[a] * sub_inv[a][b] * bt[b] for a in range(m) for b in range(m))
        if knapp_hartung:
            qm_p = float(FisherF(m, dof).sf(qm / m))
        else:
            qm_p = float(ChiSquare(m).sf(qm))
    notes: list[str] = []
    if not converged:
        notes.append("Fisher scoring did not converge")
    if tau2 == 0.0 and method != "FE":
        notes.append("tau^2 estimate truncated at zero")
    return MetaRegression(
        method=method,
        knapp_hartung=knapp_hartung,
        k=k,
        p=p,
        names=labels,
        coefficients=tuple(beta),
        standard_errors=se,
        statistics=stat,
        p_values=pvals,
        ci_lower=lower,
        ci_upper=upper,
        level=conf,
        covariance=cov,
        tau2=tau2,
        tau2_se=tau2_se,
        qe=qe,
        qe_df=dof,
        qe_p_value=float(ChiSquare(dof).sf(qe)),
        qm=qm,
        qm_df=m,
        qm_p_value=qm_p,
        tested=idx,
        variance_factor=factor,
        converged=converged,
        notes=tuple(notes),
    )


@_equation("EQ-MEAS-INT-021")
@_source(
    "REF-VIECHTBAUER-2010",
    where="Section 3.1, Dichotomous data, p. 7; Section 3.2, BCG example",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the log risk ratio and shows its calculation from counts. The "
        "sampling-variance expression and edge-case policy are additional."
    ),
)
@_scientific_method(
    "uncertis.log_risk_ratio_effects",
    operation="measurement.comparison.effect_size_from_counts",
)
def log_risk_ratio_effects(
    events_treated: Sequence[int],
    nonevents_treated: Sequence[int],
    events_control: Sequence[int],
    nonevents_control: Sequence[int],
    *,
    add: float = 0.5,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return log relative risks and their sampling variances from 2x2 tables.

    ``y = log((a / n1) / (c / n2))`` and
    ``v = 1/a - 1/n1 + 1/c - 1/n2`` with ``n1 = a + b`` and ``n2 = c + d``.
    A table with a zero cell gets ``add`` added to every cell (the default
    ``0.5`` of the source's ``to = "only0"``); with ``add = 0`` a zero cell
    is refused.

    Args:
        events_treated: Events in the treated group (cell ``a``).
        nonevents_treated: Non-events in the treated group (``b``).
        events_control: Events in the control group (``c``).
        nonevents_control: Non-events in the control group (``d``).
        add: Continuity constant for tables with a zero cell.

    Returns:
        ``(effects, variances)``.

    Raises:
        ValueError: If the sequences differ in length, a count is negative
            or a zero cell remains.

    Equation:
        [EQ-MEAS-INT-021].

    References:
        [REF-VIECHTBAUER-2010] (Section 3.1, the log relative risk of the
        BCG example; the variance formula is the standard large-sample one
        and is checked against the printed values).

    """
    cols = (events_treated, nonevents_treated, events_control, nonevents_control)
    k = len(events_treated)
    if any(len(c) != k for c in cols) or k == 0:
        raise ValueError("the four count sequences must have the same length")
    if add < 0 or not math.isfinite(add):
        raise ValueError("add must be non-negative and finite")
    effects: list[float] = []
    variances: list[float] = []
    for i in range(k):
        a, b, c, d = (float(col[i]) for col in cols)
        if min(a, b, c, d) < 0:
            raise ValueError("counts must be non-negative")
        if min(a, b, c, d) == 0:
            a, b, c, d = a + add, b + add, c + add, d + add
        if min(a, b, c, d) <= 0:
            raise ValueError("a zero cell needs a positive continuity constant")
        n1, n2 = a + b, c + d
        effects.append(math.log((a / n1) / (c / n2)))
        variances.append(1.0 / a - 1.0 / n1 + 1.0 / c - 1.0 / n2)
    return tuple(effects), tuple(variances)
