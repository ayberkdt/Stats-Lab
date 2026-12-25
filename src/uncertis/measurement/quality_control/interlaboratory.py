"""Interlaboratory comparison: consensus values with dark uncertainty.

Laboratories that disagree by more than their stated uncertainties allow
need a consensus value whose uncertainty says so. The random-effects model
``x_i = mu + lambda_i + e_i`` with ``lambda_i ~ (0, tau^2 C)`` and ``e_i``
of stated variance ``u_i^2`` is fitted by four estimators of ``tau^2``
[EQ-MEAS-ILC-001]:

- the DerSimonian-Laird moment estimator, with its unconstrained value kept
  beside the truncated one;
- the Paule-Mandel root of the generalized Q equation;
- maximum likelihood, with the standard uncertainty from the observed
  information on ``(mu, tau^2)`` [EQ-MEAS-ILC-003];
- restricted maximum likelihood.

Every result names its estimator; the interval is a method of the result,
so the standard uncertainty of one estimator is never printed with the
interval of another. Heterogeneity is reported as Cochran's ``Q``, ``I^2``,
the Birge ratio and the Knapp-Hartung standard uncertainty
[EQ-MEAS-ILC-002]. The stated ``u_i`` can themselves be treated as
estimates with finite degrees of freedom in a parametric Monte Carlo run
[EQ-MEAS-ILC-005]; two or three results are compared with the GUM
combinations of the average [EQ-MEAS-ILC-006].

Performance scores for a participant (``z``, ``zeta`` and ``E_n``) carry
the covariance with the assigned value when the participant helped to
compute it [EQ-MEAS-ILC-004].

References:
    [REF-DERSIMONIAN-LAIRD-1986], [REF-PAULE-MANDEL-1982],
    [REF-KNAPP-HARTUNG-2003], [REF-POSSOLO-2015], [REF-COX-2002],
    [REF-ISO-13528-2022], [REF-HIGGINS-THOMPSON-2002].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist, median
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    require_probability,
    resolve_stream,
)
from uncertis.core._checks import known_number
from uncertis.numerics.linalg import (
    inverse_spd,
    log_det_spd,
    solve_spd,
    symmetric_eigen,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import StudentT
from uncertis.uq import welch_satterthwaite

__all__ = [
    "ConsensusFit",
    "ConsensusInterval",
    "ConsensusMonteCarlo",
    "DegreeOfEquivalence",
    "ProficiencyScores",
    "ResultCombination",
    "combine_results",
    "consensus_monte_carlo",
    "consensus_value",
    "degrees_of_equivalence",
    "leave_one_out",
    "participant_covariance",
    "proficiency_scores",
    "uncertainty_degrees_of_freedom",
]

Method = Literal["DL", "PM", "ML", "REML", "FE"]
_METHODS = ("DL", "PM", "ML", "REML", "FE")
_GRID = 240
_NORMAL = NormalDist()

Matrix = tuple[tuple[float, ...], ...]


# ------------------------------------------------------------ validation


@_equation("EQ-MEAS-ILC-001")
def _checked(x: Sequence[float], u: Sequence[float]) -> tuple[list[float], list[float]]:
    """Validate the results and their stated standard uncertainties.

    Args:
        x: Reported values.
        u: Stated standard uncertainties.

    Returns:
        Both sequences as lists of floats.

    Raises:
        ValueError: If fewer than two results are given, the lengths differ
            or an uncertainty is not positive.

    References:
        [EQ-MEAS-ILC-001]. No mathematical equation is evaluated.

    """
    if len(x) != len(u):
        raise ValueError("one standard uncertainty per result is required")
    if len(x) < 2:
        raise ValueError("a consensus needs at least two results")
    xs = [require_finite_real(v, name="x") for v in x]
    us = [require_finite_real(v, name="u") for v in u]
    if any(not v > 0.0 for v in us):
        raise ValueError("stated standard uncertainties must be positive")
    return xs, us


@_equation("EQ-MEAS-ILC-001")
def _correlation_matrix(
    size: int, correlations: Mapping[tuple[int, int], float] | None
) -> Matrix | None:
    """Build the laboratory-effect correlation matrix ``C``.

    Args:
        size: Number of results.
        correlations: Correlation of the laboratory effects keyed by index
            pair, or ``None`` for independent effects.

    Returns:
        ``C`` with a unit diagonal, or ``None`` when ``C`` is the identity.

    Raises:
        ValueError: If an index is out of range, a pair repeats a lab or a
            correlation is outside ``(-1, 1)``.

    References:
        [EQ-MEAS-ILC-001]. No mathematical equation is evaluated.

    """
    if not correlations:
        return None
    c = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    for (i, j), r in correlations.items():
        if not (0 <= i < size and 0 <= j < size) or i == j:
            raise ValueError("correlation pairs need two different valid indices")
        value = require_finite_real(r, name="correlation")
        if not -1.0 < value < 1.0:
            raise ValueError("correlations must lie in (-1, 1)")
        c[i][j] = c[j][i] = value
    return tuple(tuple(row) for row in c)


# --------------------------------------------------------------- the fit


@dataclass(frozen=True)
class _Gls:
    """Generalized-least-squares quantities at one value of ``tau^2``.

    Attributes:
        mu: Estimate of the common mean.
        precision: ``1' Sigma^-1 1``.
        q: ``(x - mu 1)' Sigma^-1 (x - mu 1)``.
        log_det: ``log det Sigma``.

    References:
        [EQ-MEAS-ILC-001].

    """

    mu: float
    precision: float
    q: float
    log_det: float


@_equation("EQ-MEAS-ILC-001")
def _covariance(u2: Sequence[float], tau2: float, corr: Matrix | None) -> Matrix:
    """Return ``Sigma = tau^2 C + diag(u^2)``.

    Args:
        u2: Squared stated uncertainties.
        tau2: Between-laboratory variance.
        corr: Correlation matrix ``C`` or ``None`` for the identity.

    Returns:
        The covariance matrix of the results.

    References:
        [EQ-MEAS-ILC-001].

    """
    n = len(u2)
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            c = (1.0 if i == j else 0.0) if corr is None else corr[i][j]
            row.append(tau2 * c + (u2[i] if i == j else 0.0))
        rows.append(tuple(row))
    return tuple(rows)


@_equation("EQ-MEAS-ILC-001")
def _gls(
    x: Sequence[float], u2: Sequence[float], tau2: float, corr: Matrix | None
) -> _Gls:
    """Evaluate the generalized least squares quantities at ``tau^2``.

    Args:
        x: Reported values.
        u2: Squared stated uncertainties.
        tau2: Between-laboratory variance.
        corr: Correlation matrix ``C`` or ``None``.

    Returns:
        The weighted mean, ``1' Sigma^-1 1``, the residual quadratic form and
        ``log det Sigma``.

    References:
        [EQ-MEAS-ILC-001].

    """
    n = len(x)
    if corr is None:
        s = [v + tau2 for v in u2]
        w = [1.0 / v for v in s]
        precision = math.fsum(w)
        mu = math.fsum(a * b for a, b in zip(w, x, strict=True)) / precision
        q = math.fsum(a * (b - mu) ** 2 for a, b in zip(w, x, strict=True))
        return _Gls(mu, precision, q, math.fsum(math.log(v) for v in s))
    sigma = _covariance(u2, tau2, corr)
    ones = solve_spd(sigma, (1.0,) * n)
    xs = solve_spd(sigma, tuple(x))
    precision = math.fsum(ones)
    mu = math.fsum(xs) / precision
    resid = [v - mu for v in x]
    inv_r = solve_spd(sigma, tuple(resid))
    q = math.fsum(a * b for a, b in zip(resid, inv_r, strict=True))
    return _Gls(mu, precision, q, float(log_det_spd(sigma)))


@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
def _golden_maximum(
    objective: Callable[[float], float], lower: float, upper: float
) -> float:
    """Maximize a unimodal function on a bracket by golden-section search.

    Args:
        objective: Callable of one float returning a float.
        lower: Left end of the bracket.
        upper: Right end of the bracket.

    Returns:
        The location of the maximum within the bracket.

    References:
        [REF-DERSIMONIAN-LAIRD-1986]. No mathematical equation is evaluated.

    """
    f = objective
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    lo, hi = lower, upper
    for _ in range(90):
        a = hi - ratio * (hi - lo)
        b = lo + ratio * (hi - lo)
        if f(a) > f(b):
            hi = b
        else:
            lo = a
    return 0.5 * (lo + hi)


@_equation("EQ-MEAS-ILC-001")
def _maximize_tau(objective: Callable[[float], float], upper: float) -> float:
    """Maximize an objective of ``tau >= 0`` including the boundary.

    A grid over ``[0, upper]`` locates the best cell, which a golden-section
    search then refines; the boundary value ``tau = 0`` competes with the
    interior optimum.

    Args:
        objective: Callable of ``tau`` returning a float to maximize.
        upper: Largest ``tau`` considered.

    Returns:
        The maximizing ``tau``, zero when the boundary wins.

    References:
        [EQ-MEAS-ILC-001].

    """
    f = objective
    grid = [upper * i / _GRID for i in range(_GRID + 1)]
    values = [f(t) for t in grid]
    best = max(range(len(grid)), key=values.__getitem__)
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, _GRID)]
    tau = _golden_maximum(objective, lo, hi)
    if f(0.0) >= f(tau):
        return 0.0
    return tau


@dataclass(frozen=True)
class ConsensusInterval:
    """Interval for a consensus value, labelled with its construction.

    Attributes:
        method: Estimator of the fit the interval belongs to.
        kind: ``"normal"`` (model-based ``u``, normal quantile),
            ``"t"`` (model-based ``u``, ``t`` on ``n - 1`` degrees of
            freedom) or ``"knapp-hartung"`` (Knapp-Hartung ``u``, ``t`` on
            ``n - 1`` degrees of freedom).
        level: Coverage probability.
        lower: Lower end.
        upper: Upper end.
        quantile: Multiplier of the standard uncertainty.
        standard_uncertainty: Standard uncertainty the multiplier applies to.

    References:
        [EQ-MEAS-ILC-002], [REF-KNAPP-HARTUNG-2003].

    """

    method: str
    kind: str
    level: float
    lower: float
    upper: float
    quantile: float
    standard_uncertainty: float


@dataclass(frozen=True)
class ConsensusFit:
    """A random-effects consensus value and its heterogeneity statistics.

    Attributes:
        method: ``"DL"``, ``"PM"``, ``"ML"``, ``"REML"`` or ``"FE"`` (the
            inverse-variance weighted mean, ``tau`` fixed at zero).
        x: Reported values.
        u: Stated standard uncertainties.
        mu: Consensus value.
        tau2: Between-laboratory variance used (truncated at zero).
        tau: ``sqrt(tau2)``.
        tau2_unconstrained: The estimate before truncation; equal to
            ``tau2`` for the likelihood estimators, which maximize over
            ``tau >= 0``, and negative for a moment estimate that was cut.
        u_mu: Model-based standard uncertainty ``1 / sqrt(1' Sigma^-1 1)``;
            for ``"ML"`` with ``tau > 0`` the standard uncertainty from the
            observed information on ``(mu, tau^2)``.
        u_kh: Knapp-Hartung standard uncertainty,
            ``u_mu sqrt(Q_tau / (n - 1))``, not clipped at one.
        q: Cochran's ``Q`` of the inverse-variance weighted mean.
        dof: ``n - 1``.
        i2: ``max(0, (Q - dof) / Q)``.
        birge_ratio: ``sqrt(Q / dof)``.
        weighted_mean: Inverse-variance weighted mean (``tau = 0``).
        u_weighted_mean: ``1 / sqrt(sum 1 / u_i^2)``.
        weights: Normalized weights of the consensus (``None`` with
            correlated laboratory effects).
        correlated: Whether laboratory effects were correlated.
        notes: Warnings that belong next to the result: a ``tau`` that is
            essentially unidentified with two results, a truncation at zero.

    References:
        [EQ-MEAS-ILC-001], [EQ-MEAS-ILC-002], [EQ-MEAS-ILC-003].

    """

    method: str
    x: tuple[float, ...]
    u: tuple[float, ...]
    mu: float
    tau2: float
    tau: float
    tau2_unconstrained: float
    u_mu: float
    u_kh: float
    q: float
    dof: int
    i2: float
    birge_ratio: float
    weighted_mean: float
    u_weighted_mean: float
    weights: tuple[float, ...] | None
    correlated: bool
    notes: tuple[str, ...] = ()

    @property
    @_equation("EQ-MEAS-ILC-001")
    def size(self) -> int:
        """Return the number of results.

        Returns:
            ``len(x)``.

        References:
            No mathematical equation is evaluated. [EQ-MEAS-ILC-001].

        """
        return len(self.x)

    @_equation("EQ-MEAS-ILC-002")
    @_source("REF-KNAPP-HARTUNG-2003", where=None, relation="background")
    def interval(
        self,
        level: float = 0.95,
        kind: Literal["normal", "t", "knapp-hartung"] = "normal",
    ) -> ConsensusInterval:
        """Return a labelled interval for the consensus value.

        Args:
            level: Coverage probability in ``(0, 1)``.
            kind: ``"normal"``, ``"t"`` or ``"knapp-hartung"``; see
                :class:`ConsensusInterval`.

        Returns:
            The interval with the estimator, construction and multiplier.

        Raises:
            ValueError: If ``kind`` is unknown or ``level`` invalid.

        References:
            [EQ-MEAS-ILC-002], [REF-KNAPP-HARTUNG-2003].

        """
        p = require_probability(level, name="level")
        q = 0.5 + p / 2.0
        if kind == "normal":
            m, s = float(_NORMAL.inv_cdf(q)), self.u_mu
        elif kind == "t":
            m, s = float(StudentT(self.dof).quantile(q)), self.u_mu
        elif kind == "knapp-hartung":
            m, s = float(StudentT(self.dof).quantile(q)), self.u_kh
        else:
            raise ValueError("kind must be 'normal', 't' or 'knapp-hartung'")
        return ConsensusInterval(
            self.method, kind, p, self.mu - m * s, self.mu + m * s, m, s
        )


@_equation("EQ-MEAS-ILC-001")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
def _dl_moment(x: Sequence[float], u2: Sequence[float], corr: Matrix | None) -> float:
    """Return the unconstrained DerSimonian-Laird moment estimate.

    Args:
        x: Reported values.
        u2: Squared stated uncertainties.
        corr: Correlation matrix ``C`` or ``None``.

    Returns:
        ``(Q - (n - 1)) / tr(P C)`` with ``P`` the projection of the
        inverse-variance weights; ``tr(P C)`` is ``S - sum(w^2) / S`` for
        independent laboratory effects, evaluated as the equal sum
        ``sum_i (w_i / S) sum_(j != i) w_j`` without cancellation.

    References:
        [EQ-MEAS-ILC-001], [REF-DERSIMONIAN-LAIRD-1986].

    """
    n = len(x)
    w = [1.0 / v for v in u2]
    s = math.fsum(w)
    mean = math.fsum(a * b for a, b in zip(w, x, strict=True)) / s
    q = math.fsum(a * (b - mean) ** 2 for a, b in zip(w, x, strict=True))
    if corr is None:
        # S - sum(w^2) / S = sum_i (w_i / S) sum_{j != i} w_j: positive terms only,
        # so a laboratory that dominates the weights does not cancel the trace.
        trace = math.fsum(
            (a / s) * math.fsum(w[:i] + w[i + 1 :]) for i, a in enumerate(w)
        )
    else:
        trace = math.fsum(
            ((w[i] if i == j else 0.0) - w[i] * w[j] / s) * corr[i][j]
            for i in range(n)
            for j in range(n)
        )
    return (q - (n - 1)) / trace


@_equation("EQ-MEAS-ILC-001")
@_source(
    "REF-PAULE-MANDEL-1982",
    where="Section 4, Eq. (5)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
def _pm_root(x: Sequence[float], u2: Sequence[float], corr: Matrix | None) -> float:
    """Solve the generalized Q equation ``Q(tau^2) = n - 1``.

    Args:
        x: Reported values.
        u2: Squared stated uncertainties.
        corr: Correlation matrix ``C`` or ``None``.

    Returns:
        The root, or zero when ``Q(0) <= n - 1``.

    References:
        [EQ-MEAS-ILC-001], [REF-PAULE-MANDEL-1982, Section 4, Eq. (5)].

    """
    n = len(x)

    def gap(tau2: float) -> float:
        """Return ``Q(tau^2) - (n - 1)``.

        Args:
            tau2: Between-laboratory variance.

        Returns:
            The generalized Q statistic minus its degrees of freedom.

        References:
            [EQ-MEAS-ILC-001], [REF-PAULE-MANDEL-1982].

        """
        return _gls(x, u2, tau2, corr).q - (n - 1)

    if gap(0.0) <= 0.0:
        return 0.0
    upper = max(max(x) - min(x), math.sqrt(max(u2))) ** 2 + 1e-12
    for _ in range(200):
        if gap(upper) < 0.0:
            break
        upper *= 2.0
    return float(brent_root(gap, 0.0, upper, tolerance=1e-15 * upper).root)


@_equation("EQ-MEAS-ILC-003")
def _observed_information_u(
    x: Sequence[float], u2: Sequence[float], tau2: float, corr: Matrix | None
) -> float:
    """Return ``u(mu)`` from the joint observed information on ``(mu, tau^2)``.

    Args:
        x: Reported values.
        u2: Squared stated uncertainties.
        tau2: Maximum-likelihood ``tau^2`` (positive).
        corr: Correlation matrix ``C`` or ``None``.

    Returns:
        ``sqrt([I^-1]_(mu mu))`` for the information matrix
        ``I = -Hessian`` of the log-likelihood at the maximum.

    References:
        [EQ-MEAS-ILC-003].

    """
    n = len(x)
    sigma = _covariance(u2, tau2, corr)
    inv = inverse_spd(sigma)
    c = (
        corr
        if corr is not None
        else tuple(tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n))
    )
    mu = _gls(x, u2, tau2, corr).mu
    r = [v - mu for v in x]
    # M = Sigma^-1 C
    m = [
        [math.fsum(inv[i][a] * c[a][j] for a in range(n)) for j in range(n)]
        for i in range(n)
    ]

    def apply(mat: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
        """Return ``mat v``.

        Args:
            mat: Square matrix.
            v: Vector.

        Returns:
            The matrix-vector product.

        References:
            [EQ-MEAS-ILC-003]. No mathematical equation is evaluated.

        """
        return [
            math.fsum(mat[i][j] * v[j] for j in range(len(v))) for i in range(len(v))
        ]

    inv_r = apply(inv, r)
    m_inv_r = apply(m, inv_r)  # Sigma^-1 C Sigma^-1 r
    i_mm = math.fsum(math.fsum(row) for row in inv)
    i_mt = math.fsum(m_inv_r)  # 1' Sigma^-1 C Sigma^-1 r
    mm_inv_r = apply(m, m_inv_r)  # (Sigma^-1 C)^2 Sigma^-1 r
    quad = math.fsum(a * b for a, b in zip(r, mm_inv_r, strict=True))
    trace = math.fsum(m[i][j] * m[j][i] for i in range(n) for j in range(n))
    i_tt = quad - 0.5 * trace
    determinant = i_mm * i_tt - i_mt * i_mt
    if not (i_mm > 0.0 and i_tt > 0.0 and determinant > 0.0):
        return 1.0 / math.sqrt(i_mm)
    return math.sqrt(i_tt / determinant)


@_equation("EQ-MEAS-ILC-001")
@_equation("EQ-MEAS-ILC-002")
@_equation("EQ-MEAS-ILC-003")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
@_source(
    "REF-PAULE-MANDEL-1982",
    where="Section 4, Eq. (5)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_source(
    "REF-POSSOLO-2015",
    where="Example E10, pp. 42-44; Example E21, pp. 68-69",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the normal random-effects measurement model and illustrates "
        "multiple choices of estimator."
    ),
)
@_scientific_method(
    "uncertis.consensus_value",
    operation="measurement.interlaboratory.consensus_estimate",
)
def consensus_value(
    x: Sequence[float],
    u: Sequence[float],
    *,
    method: Method = "DL",
    lab_effect_correlations: Mapping[tuple[int, int], float] | None = None,
) -> ConsensusFit:
    """Fit the random-effects consensus model and name its estimator.

    The model is ``x ~ N(mu 1, tau^2 C + diag(u^2))``. ``"DL"`` and ``"PM"``
    estimate ``tau^2`` by moments; ``"ML"`` and ``"REML"`` maximize the
    (restricted) likelihood over ``tau >= 0`` by a grid and golden-section
    search; ``"FE"`` fixes ``tau = 0``.

    Args:
        x: Reported values of the laboratories.
        u: Stated standard uncertainties, all positive.
        method: Estimator of ``tau^2``.
        lab_effect_correlations: Correlations of the laboratory effects
            ``lambda_i`` keyed by index pair, for laboratories that share
            an apparatus or a team. ``None`` means independent effects.

    Returns:
        The :class:`ConsensusFit`; with two results the fit reports
        ``tau`` but it is essentially unidentified, which the caller should
        say next to the result.

    Raises:
        ValueError: If the inputs are invalid or ``method`` is unknown.

    Equation:
        [EQ-MEAS-ILC-001], [EQ-MEAS-ILC-002], [EQ-MEAS-ILC-003].

    References:
        [REF-DERSIMONIAN-LAIRD-1986], [REF-PAULE-MANDEL-1982, Section 4, Eq. (5)],
        [REF-POSSOLO-2015, Examples E10, E21, E23 and E30].

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    xs, us = _checked(x, u)
    n = len(xs)
    u2 = [v * v for v in us]
    corr = _correlation_matrix(n, lab_effect_correlations)

    fixed = _gls(xs, u2, 0.0, None)
    q0 = fixed.q
    dof = n - 1
    i2 = max(0.0, (q0 - dof) / q0) if q0 > 0.0 else 0.0
    birge = math.sqrt(q0 / dof)

    raw = _dl_moment(xs, u2, corr)
    upper = 4.0 * (max(xs) - min(xs) + max(us))

    def reml_objective(tau: float) -> float:
        """Return the restricted log-likelihood at ``tau``.

        Args:
            tau: Between-laboratory standard deviation.

        Returns:
            The restricted log-likelihood up to a constant.

        References:
            [EQ-MEAS-ILC-001].

        """
        g = _gls(xs, u2, tau * tau, corr)
        return -0.5 * (g.log_det + g.q + math.log(g.precision))

    def ml_objective(tau: float) -> float:
        """Return the profile log-likelihood at ``tau``.

        Args:
            tau: Between-laboratory standard deviation.

        Returns:
            The log-likelihood at the generalized-least-squares mean, up to
            a constant.

        References:
            [EQ-MEAS-ILC-001].

        """
        g = _gls(xs, u2, tau * tau, corr)
        return -0.5 * (g.log_det + g.q)

    if method == "DL":
        tau2, unconstrained = max(0.0, raw), raw
    elif method == "PM":
        tau2 = _pm_root(xs, u2, corr)
        unconstrained = tau2
    elif method == "FE":
        tau2, unconstrained = 0.0, 0.0
    else:
        objective = ml_objective if method == "ML" else reml_objective
        tau = _maximize_tau(objective, upper)
        tau2 = tau * tau
        unconstrained = tau2
    notes = []
    if n == 2:
        notes.append(
            "two results: tau is essentially unidentified and the model "
            "choice, not the data, sets the uncertainty"
        )
    if method in ("DL", "PM") and tau2 == 0.0 and (method == "PM" or raw < 0.0):
        notes.append("tau^2 truncated at zero: the results are homogeneous")
    g = _gls(xs, u2, tau2, corr)
    u_mu = 1.0 / math.sqrt(g.precision)
    if method == "ML" and tau2 > 0.0:
        u_mu = _observed_information_u(xs, u2, tau2, corr)
    u_kh = math.sqrt(g.q / (dof * g.precision))
    weights = None
    if corr is None:
        w = [1.0 / (v + tau2) for v in u2]
        total = math.fsum(w)
        weights = tuple(v / total for v in w)
    return ConsensusFit(
        method=method,
        x=tuple(xs),
        u=tuple(us),
        mu=g.mu,
        tau2=tau2,
        tau=math.sqrt(tau2),
        tau2_unconstrained=unconstrained,
        u_mu=u_mu,
        u_kh=u_kh,
        q=q0,
        dof=dof,
        i2=i2,
        birge_ratio=birge,
        weighted_mean=fixed.mu,
        u_weighted_mean=1.0 / math.sqrt(fixed.precision),
        weights=weights,
        correlated=corr is not None,
        notes=tuple(notes),
    )


@_equation("EQ-MEAS-ILC-001")
@_source("REF-COX-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.leave_one_out",
    operation="measurement.quality_control.consensus_sensitivity",
)
def leave_one_out(fit: ConsensusFit) -> tuple[ConsensusFit, ...]:
    """Refit the consensus with each laboratory left out in turn.

    Args:
        fit: Fit of independent laboratory effects.

    Returns:
        One fit per omitted laboratory, with the same estimator.

    Raises:
        ValueError: If the fit has correlated effects or fewer than three
            laboratories.

    References:
        [EQ-MEAS-ILC-001], [REF-COX-2002].

    """
    if fit.correlated:
        raise ValueError("leave-one-out is defined for independent effects")
    if fit.size < 3:
        raise ValueError("leave-one-out needs at least three results")
    out = []
    for i in range(fit.size):
        xs = fit.x[:i] + fit.x[i + 1 :]
        us = fit.u[:i] + fit.u[i + 1 :]
        out.append(consensus_value(xs, us, method=fit.method))  # type: ignore[arg-type]
    return tuple(out)


@dataclass(frozen=True)
class DegreeOfEquivalence:
    """Deviation of one laboratory from the consensus with its covariance.

    Attributes:
        index: Position of the laboratory.
        deviation: ``x_i - mu``.
        standard_uncertainty: ``sqrt(u_i^2 + tau^2 - 2 cov + u(mu)^2)`` with
            ``cov = w_i (u_i^2 + tau^2)`` for the normalized weight ``w_i``;
            evaluated as ``sqrt(v_i (1 - w_i))`` with ``v_i = u_i^2 + tau^2``,
            ``1 - w_i`` being the sum of the other laboratories' inverse
            variances over the total, so that a dominant laboratory does not
            cancel.
        ratio: ``deviation / standard_uncertainty``.

    References:
        [EQ-MEAS-ILC-004], [REF-COX-2002].

    """

    index: int
    deviation: float
    standard_uncertainty: float
    ratio: float


@_equation("EQ-MEAS-ILC-004")
@_source("REF-COX-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.degrees_of_equivalence",
    operation="measurement.interlaboratory.degree_of_equivalence",
)
def degrees_of_equivalence(fit: ConsensusFit) -> tuple[DegreeOfEquivalence, ...]:
    """Return each laboratory's deviation from its own consensus.

    The consensus contains the laboratory, so the deviation has a negative
    covariance contribution that a naive ``sqrt(u_i^2 + u(mu)^2)`` ignores.

    Args:
        fit: Fit of independent laboratory effects.

    Returns:
        One :class:`DegreeOfEquivalence` per laboratory.

    Raises:
        ValueError: If the fit has correlated laboratory effects or a
            standard uncertainty is not a positive finite double.

    References:
        [EQ-MEAS-ILC-004], [REF-COX-2002].

    """
    if fit.correlated or fit.weights is None:
        raise ValueError("degrees of equivalence need independent effects")
    variances = [ui * ui + fit.tau2 for ui in fit.u]
    inverse = [1.0 / v for v in variances]
    total = math.fsum(inverse)
    # With the model-based uncertainty of the mean, u(mu)^2 = 1 / sum(1 / v_j) and
    # w_i v_i = u(mu)^2, so v_i - 2 w_i v_i + u(mu)^2 = v_i (1 - w_i), and
    # 1 - w_i = sum_{j != i} v_j^-1 / sum_k v_k^-1 is a sum of positive terms.
    # The maximum-likelihood fit with tau > 0 reports the observed-information
    # uncertainty instead; its difference from the model-based value is added.
    observed = fit.method == "ML" and fit.tau2 > 0.0
    out = []
    for i, (xi, vi) in enumerate(zip(fit.x, variances, strict=True)):
        others = math.fsum(inverse[:i] + inverse[i + 1 :])
        if observed:
            variance = vi * (others / total) + (fit.u_mu**2 - 1.0 / total)
            s = math.sqrt(variance) if variance > 0.0 else 0.0
        else:
            s = math.sqrt(vi) * math.sqrt(others / total)
        if not s > 0.0 or not math.isfinite(s):
            raise ValueError(
                f"the standard uncertainty of the deviation of result {i} is not "
                "representable as a positive finite double"
            )
        d = xi - fit.mu
        out.append(DegreeOfEquivalence(i, d, s, d / s))
    return tuple(out)


@_equation("EQ-MEAS-ILC-004")
@_source("REF-COX-2002", where=None, relation="background")
def participant_covariance(fit: ConsensusFit, index: int) -> float:
    """Return ``cov(x_i, mu)`` of a participant with a consensus it helped form.

    Args:
        fit: Fit of independent laboratory effects.
        index: Position of the participant.

    Returns:
        ``w_i (u_i^2 + tau^2)`` with ``w_i`` the normalized weight; the
        value is the ``covariance`` argument of :func:`proficiency_scores`.

    Raises:
        ValueError: If the fit has correlated effects or ``index`` is out of
            range.

    References:
        [EQ-MEAS-ILC-004], [REF-COX-2002].

    """
    if fit.correlated or fit.weights is None:
        raise ValueError("the covariance is defined for independent effects")
    if not 0 <= index < fit.size:
        raise ValueError("index out of range")
    return fit.weights[index] * (fit.u[index] ** 2 + fit.tau2)


# ----------------------------------------------------- performance scores


@dataclass(frozen=True)
class ProficiencyScores:
    """Performance of one participant against an assigned value.

    Attributes:
        deviation: ``x - x_pt``.
        z: ``(x - x_pt) / sigma_pt``; fitness for the scheme's purpose.
        zeta: ``(x - x_pt) / sqrt(u(x)^2 + u(x_pt)^2 - 2 cov)``; whether the
            participant's own uncertainty covers the deviation.
        e_n: The same at expanded uncertainty with factor ``k``; equal to
            ``zeta / k`` when ``k`` is common.
        coverage_factor: ``k`` used for ``E_n``.
        covariance: ``cov(x, x_pt)`` removed from the denominators.

    References:
        [EQ-MEAS-ILC-004], [REF-ISO-13528-2022].

    """

    deviation: float
    z: float
    zeta: float
    e_n: float
    coverage_factor: float
    covariance: float

    @_equation("EQ-MEAS-ILC-004")
    def z_within(self, limit: float = 2.0) -> bool:
        """Return whether ``|z|`` is within ``limit``.

        Args:
            limit: Action limit, 2 by convention of the scheme.

        Returns:
            ``abs(z) <= limit``.

        References:
            [EQ-MEAS-ILC-004]. No mathematical equation is evaluated.

        """
        return abs(self.z) <= limit

    @_equation("EQ-MEAS-ILC-004")
    def uncertainty_covers(self, limit: float = 2.0) -> bool:
        """Return whether ``|zeta|`` is within ``limit``.

        Args:
            limit: Limit on the normalized deviation.

        Returns:
            ``abs(zeta) <= limit``; a result can be acceptable by ``z``
            while its stated uncertainty is too small.

        References:
            [EQ-MEAS-ILC-004]. No mathematical equation is evaluated.

        """
        return abs(self.zeta) <= limit


@_equation("EQ-MEAS-ILC-004")
@_source("REF-COX-2002", where=None, relation="background")
@_source("REF-ISO-13528-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.proficiency_scores",
    operation="measurement.proficiency.performance_scores",
)
def proficiency_scores(
    x: float,
    u_x: float,
    x_pt: float,
    u_pt: float,
    sigma_pt: float,
    *,
    coverage_factor: float = 2.0,
    covariance: float = 0.0,
) -> ProficiencyScores:
    """Compute ``z``, ``zeta`` and ``E_n`` for one participant.

    Args:
        x: Participant's result.
        u_x: Participant's standard uncertainty.
        x_pt: Assigned value.
        u_pt: Standard uncertainty of the assigned value.
        sigma_pt: Standard deviation for proficiency assessment.
        coverage_factor: ``k`` applied to both uncertainties for ``E_n``.
        covariance: ``cov(x, x_pt)``, nonzero when the assigned value was
            computed from the participant's own result.

    Returns:
        The three scores; the caller reports both the ``z`` and the
        ``zeta`` statements.

    Raises:
        ValueError: If a spread is not positive or the covariance makes a
            denominator variance non-positive.

    Equation:
        [EQ-MEAS-ILC-004].

    References:
        [REF-ISO-13528-2022], [REF-COX-2002].

    """
    xv = require_finite_real(x, name="x")
    ux = require_finite_real(u_x, name="u_x")
    xp = require_finite_real(x_pt, name="x_pt")
    up = require_finite_real(u_pt, name="u_pt")
    sp = require_finite_real(sigma_pt, name="sigma_pt")
    k = require_finite_real(coverage_factor, name="coverage_factor")
    cov = require_finite_real(covariance, name="covariance")
    if not (ux > 0.0 and up >= 0.0 and sp > 0.0 and k > 0.0):
        raise ValueError("uncertainties, sigma_pt and k must be positive")
    variance = ux * ux + up * up - 2.0 * cov
    if not variance > 0.0:
        raise ValueError("the covariance leaves a non-positive variance")
    d = xv - xp
    root = math.sqrt(variance)
    return ProficiencyScores(d, d / sp, d / root, d / (k * root), k, cov)


# ----------------------------------------------------- degrees of freedom


@_equation("EQ-MEAS-ILC-005")
@_source(
    "REF-POSSOLO-2015",
    where="Example E23, p. 72",
    review="equation_read",
    relation="background",
    note=(
        "Estimates degrees of freedom from the chi-square variance of "
        "normalized reported variances, with a robust scaled-MAD option."
    ),
)
@_scientific_method(
    "uncertis.uncertainty_degrees_of_freedom",
    operation="measurement.uncertainty.effective_degrees_of_freedom",
)
def uncertainty_degrees_of_freedom(
    u: Sequence[float], *, robust: bool = False
) -> float:
    """Return the effective degrees of freedom implied by the spread of ``u_j``.

    The stated uncertainties are treated as ``u_j^2 ~ sigma^2 chi^2_nu / nu``,
    whose variance is ``2 sigma^4 / nu``; ``sigma^2`` is replaced by
    ``median(u)^2`` and the variance of ``u_j^2`` by its sample variance or,
    when ``robust`` is true, by the square of ``1.4826 MAD``.

    Args:
        u: Stated standard uncertainties.
        robust: Use the median absolute deviation of ``u_j^2``.

    Returns:
        ``2 median(u)^4 / var(u^2)``.

    Raises:
        ValueError: If fewer than three values are given or ``u^2`` has no
            spread.

    References:
        [EQ-MEAS-ILC-005], [REF-POSSOLO-2015, Examples E23 and E30].

    """
    us = [require_finite_real(v, name="u") for v in u]
    if len(us) < 3 or any(not v > 0.0 for v in us):
        raise ValueError("at least three positive uncertainties are required")
    u2 = [v * v for v in us]
    m2 = median(u2)
    if robust:
        spread = 1.4826 * median(abs(v - m2) for v in u2)
        variance = spread * spread
    else:
        mean = math.fsum(u2) / len(u2)
        variance = math.fsum((v - mean) ** 2 for v in u2) / (len(u2) - 1)
    if not variance > 0.0:
        raise ValueError("the squared uncertainties have no spread")
    return 2.0 * median(us) ** 4 / variance


# ------------------------------------------------------------ Monte Carlo


@dataclass(frozen=True)
class ConsensusMonteCarlo:
    """Parametric Monte Carlo of the consensus with uncertain ``u_j`` and ``tau``.

    Attributes:
        method: Estimator applied in every replicate (``"DL"``).
        tau2_law: Law of ``tau^2`` in the replicates.
        dof: Degrees of freedom attributed to each stated ``u_j``.
        replicates: Number of replicates.
        mean: Mean of the replicate consensus values.
        u: Standard deviation of the replicate consensus values.
        level: Coverage probability of the interval.
        lower: Lower percentile.
        upper: Upper percentile.

    References:
        [EQ-MEAS-ILC-005], [REF-POSSOLO-2015, Examples E23 and E30].

    """

    method: str
    tau2_law: str
    dof: tuple[float, ...]
    replicates: int
    mean: float
    u: float
    level: float
    lower: float
    upper: float


@_equation("EQ-MEAS-ILC-005")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
def _searle_eigenvalues(u2: Sequence[float], tau2: float) -> list[float]:
    """Return the weights of the chi-square representation of ``Q``.

    Under ``x ~ N(mu 1, diag(u^2 + tau^2))`` the statistic ``Q`` of the
    inverse-variance weighted mean is a quadratic form, hence a weighted sum
    of independent ``chi^2_1`` variables whose weights are the eigenvalues
    of ``Sigma^(1/2) P Sigma^(1/2)``.

    Args:
        u2: Squared stated uncertainties.
        tau2: Between-laboratory variance.

    Returns:
        The non-negative eigenvalues.

    References:
        [EQ-MEAS-ILC-005], [REF-SEARLE-CASELLA-MCCULLOCH-1992].

    """
    n = len(u2)
    w = [1.0 / v for v in u2]
    s = math.fsum(w)
    sig = [v + tau2 for v in u2]
    b = tuple(
        tuple(
            (w[i] * sig[i] if i == j else 0.0)
            - math.sqrt(sig[i] * sig[j]) * w[i] * w[j] / s
            for j in range(n)
        )
        for i in range(n)
    )
    values, _ = symmetric_eigen(b)
    return [max(0.0, v) for v in values]


@_equation("EQ-MEAS-ILC-005")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
@_source(
    "REF-POSSOLO-2015",
    where="Example E23, pp. 72-73",
    review="equation_read",
    relation="background",
    note=(
        "Perturbs reported uncertainties and between-study variance and repeats "
        "the consensus analysis in a simulation."
    ),
)
@_scientific_method(
    "uncertis.consensus_monte_carlo",
    operation="measurement.quality_control.consensus_uncertainty",
)
def consensus_monte_carlo(
    fit: ConsensusFit,
    *,
    dof: float | Sequence[float] | None = None,
    replicates: int = 20000,
    seed: int | RandomStream | None = 0,
    tau2_law: Literal["searle", "lognormal"] = "searle",
    tau2_se: float | None = None,
    level: float = 0.95,
) -> ConsensusMonteCarlo:
    """Propagate the uncertainty of the ``u_j`` and of ``tau^2`` to the consensus.

    Each replicate draws ``tau^2`` (the Searle chi-square representation of
    the DerSimonian-Laird estimator, or a lognormal law with mean
    ``tau^2`` and standard error ``tau2_se``), draws
    ``u_j* = u_j sqrt(nu / chi^2_nu)``, simulates
    ``x_j* ~ N(mu, tau*^2 + u_j*^2)`` and applies the DerSimonian-Laird
    consensus with ``u_j*``.

    Args:
        fit: DerSimonian-Laird fit of independent effects.
        dof: Degrees of freedom of the stated ``u_j``, one value for all or
            one per result; default the value from
            :func:`uncertainty_degrees_of_freedom` of the fit.
        replicates: Number of replicates.
        seed: Seed or random stream.
        tau2_law: ``"searle"`` or ``"lognormal"``.
        tau2_se: Standard error of ``tau^2`` for the lognormal law.
        level: Coverage probability of the percentile interval.

    Returns:
        The standard deviation and percentile interval of the replicate
        consensus values. This is a Monte Carlo estimate with a standard
        error of order ``u / sqrt(2 replicates)``, not an exact value.

    Raises:
        ValueError: If the fit is not an independent DerSimonian-Laird fit,
            ``tau^2`` is zero for the lognormal law or an argument is
            invalid.

    Equation:
        [EQ-MEAS-ILC-005].

    References:
        [REF-POSSOLO-2015, Examples E23 and E30], [REF-DERSIMONIAN-LAIRD-1986].

    """
    if tau2_se is not None:
        known_number(tau2_se, "tau2_se")
    if fit.method != "DL" or fit.correlated:
        raise ValueError("the Monte Carlo needs an independent DL fit")
    if replicates < 100:
        raise ValueError("at least 100 replicates are required")
    p = require_probability(level, name="level")
    if dof is None:
        nus = [uncertainty_degrees_of_freedom(fit.u)] * fit.size
    elif isinstance(dof, Sequence):
        if len(dof) != fit.size:
            raise ValueError("one degree of freedom per result is required")
        nus = [float(v) for v in dof]
    else:
        nus = [float(dof)] * fit.size
    if any(not v > 0.0 for v in nus):
        raise ValueError("dof must be positive")
    n = fit.size
    u2 = [v * v for v in fit.u]
    w0 = [1.0 / v for v in u2]
    s0 = math.fsum(w0)
    trace = s0 - math.fsum(a * a for a in w0) / s0
    rng: random.Random = resolve_stream(seed).generator()
    eigenvalues: list[float] = []
    log_mean = log_sd = 0.0
    if tau2_law == "searle":
        eigenvalues = _searle_eigenvalues(u2, fit.tau2)
    elif tau2_law == "lognormal":
        if tau2_se is None or not tau2_se > 0.0 or not fit.tau2 > 0.0:
            raise ValueError("the lognormal law needs tau2 > 0 and tau2_se > 0")
        variance = math.log(1.0 + (tau2_se / fit.tau2) ** 2)
        log_sd = math.sqrt(variance)
        log_mean = math.log(fit.tau2) - 0.5 * variance
    else:
        raise ValueError("tau2_law must be 'searle' or 'lognormal'")
    draws = []
    for _ in range(replicates):
        if tau2_law == "searle":
            q = math.fsum(e * rng.gauss(0.0, 1.0) ** 2 for e in eigenvalues)
            tau2 = max(0.0, (q - (n - 1)) / trace)
        else:
            tau2 = rng.lognormvariate(log_mean, log_sd)
        sig = [
            v
            if math.isinf(nu)
            else v * math.sqrt(nu / (2.0 * rng.gammavariate(nu / 2.0, 1.0)))
            for v, nu in zip(fit.u, nus, strict=True)
        ]
        xs = [fit.mu + rng.gauss(0.0, math.sqrt(tau2 + v * v)) for v in sig]
        draws.append(_dl_mean(xs, [v * v for v in sig]))
    draws.sort()
    mean = math.fsum(draws) / replicates
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in draws) / replicates)
    lo = draws[int((1.0 - p) / 2.0 * replicates)]
    hi = draws[min(replicates - 1, int((1.0 + p) / 2.0 * replicates))]
    return ConsensusMonteCarlo(
        "DL", tau2_law, tuple(nus), replicates, mean, sd, p, lo, hi
    )


@_equation("EQ-MEAS-ILC-001")
@_source("REF-DERSIMONIAN-LAIRD-1986", where=None, relation="background")
def _dl_mean(x: Sequence[float], u2: Sequence[float]) -> float:
    """Return the DerSimonian-Laird consensus of independent results.

    Args:
        x: Reported values.
        u2: Squared stated uncertainties.

    Returns:
        ``sum(w* x) / sum(w*)`` with ``w* = 1 / (u^2 + tau^2)`` and the
        truncated moment estimate of ``tau^2``.

    References:
        [EQ-MEAS-ILC-001], [REF-DERSIMONIAN-LAIRD-1986].

    """
    tau2 = max(0.0, _dl_moment(x, u2, None))
    w = [1.0 / (v + tau2) for v in u2]
    return math.fsum(a * b for a, b in zip(w, x, strict=True)) / math.fsum(w)


# ----------------------------------------------- few results (GUM route)


@dataclass(frozen=True)
class ResultCombination:
    """Average and weighted average of a few results with their GUM interval.

    Attributes:
        average: Arithmetic mean.
        u_average: ``sqrt(sum u_i^2) / n``.
        weighted_average: Inverse-variance weighted mean.
        u_weighted_average: ``1 / sqrt(sum 1 / u_i^2)``.
        effective_dof: Welch-Satterthwaite degrees of freedom of the average
            (``None`` when no degrees of freedom were given).
        level: Coverage probability.
        coverage_factor: ``t`` quantile on the effective degrees of freedom,
            or the normal quantile.
        lower: Lower end of ``average -/+ k u``.
        upper: Upper end.

    References:
        [EQ-MEAS-ILC-006], [REF-JCGM-100-2008, Annex G.4].

    """

    average: float
    u_average: float
    weighted_average: float
    u_weighted_average: float
    effective_dof: float | None
    level: float
    coverage_factor: float
    lower: float
    upper: float


@_equation("EQ-MEAS-ILC-006")
@_source(
    "REF-JCGM-100-2008",
    where="Annex G.4.1, Eqs. (G.2a)-(G.2b)",
    review="locator_checked",
    relation="background",
    note=(
        "Supplies effective degrees of freedom for the GUM route; additional "
        "comparisons in the routine are local."
    ),
)
@_source(
    "REF-POSSOLO-2015",
    where="Example E12, p. 47",
    review="pending",
    relation="background",
    note=(
        "Compares the average and inverse-variance weighted average and gives a "
        "Welch-Satterthwaite coverage factor. The label was E11 (Microwave Step "
        "Attenuator, p. 44); the table of contents places these methods under E12 "
        "(Tin Standard Solution). The passage has to be read again at the new label."
    ),
)
@_scientific_method(
    "uncertis.combine_results", operation="measurement.interlaboratory.result_averaging"
)
def combine_results(
    x: Sequence[float],
    u: Sequence[float],
    dofs: Sequence[float] | None = None,
    *,
    level: float = 0.95,
) -> ResultCombination:
    """Combine a few results by the average and the GUM route.

    Args:
        x: Reported values.
        u: Stated standard uncertainties.
        dofs: Degrees of freedom of the stated uncertainties, or ``None``
            for the normal quantile.
        level: Coverage probability.

    Returns:
        The average, the weighted average and the Welch-Satterthwaite
        interval of the average. With two results the random-effects
        alternatives of :func:`consensus_value` give different standard
        uncertainties, and the choice of model, not the data, sets it.

    Raises:
        ValueError: If the inputs are invalid.

    Equation:
        [EQ-MEAS-ILC-006].

    References:
        [REF-POSSOLO-2015, Example E12, p. 47], [REF-JCGM-100-2008, Annex G.4].

    """
    xs, us = _checked(x, u)
    p = require_probability(level, name="level")
    n = len(xs)
    average = math.fsum(xs) / n
    u_average = math.sqrt(math.fsum(v * v for v in us)) / n
    w = [1.0 / (v * v) for v in us]
    weighted = math.fsum(a * b for a, b in zip(w, xs, strict=True)) / math.fsum(w)
    u_weighted = 1.0 / math.sqrt(math.fsum(w))
    if dofs is None:
        k = float(_NORMAL.inv_cdf(0.5 + p / 2.0))
        nu = None
    else:
        if len(dofs) != n:
            raise ValueError("one degree of freedom per result is required")
        ws = welch_satterthwaite([v / n for v in us], list(dofs), probability=p)
        k, nu = ws.coverage_factor, ws.effective_dof
    return ResultCombination(
        average,
        u_average,
        weighted,
        u_weighted,
        nu,
        p,
        k,
        average - k * u_average,
        average + k * u_average,
    )
