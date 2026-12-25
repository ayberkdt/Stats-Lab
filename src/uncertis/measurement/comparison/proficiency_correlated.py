"""Consensus value and performance scores with a joint covariance of the results.

Laboratories that calibrate against one reference standard, share a traceability chain
or use one correction factor report results whose stated uncertainties are not
independent: the joint covariance ``U`` of the results has off-diagonal entries.
:mod:`uncertis.measurement.quality_control.interlaboratory` takes independent stated
uncertainties (with correlated laboratory *effects*) and
:mod:`uncertis.measurement.comparison.consensus_correlated` structures the effects by
groups; this module takes the joint covariance of the stated uncertainties
directly:

- the generalized-least-squares consensus ``mu = 1' S^-1 x / 1' S^-1 1`` of
  ``S = U + tau^2 I``, whose variance is ``1 / 1' S^-1 1`` and whose
  covariance with *every* reported value is that same number (derived here);
- the scores ``z``, ``zeta`` and ``E_n`` of every laboratory against the
  consensus it helped form, with the covariance of the laboratory with the
  consensus in the variance of the deviation (derived here), or against a
  linear consensus with other weights, or against an external assigned value
  whose covariance with the results is stated;
- builders of the joint covariance from stated correlations or from shared
  reference standards;
- a seeded study of the coverage of ``|zeta|`` against its quantile, for the
  joint formula and for the analyst who ignores the covariance.

With a diagonal ``U`` the scores equal those of
:func:`uncertis.measurement.proficiency_scores` fed with
:func:`uncertis.measurement.participant_covariance`.

References:
    [EQ-MEAS-MSA-070], [EQ-MEAS-MSA-071], [EQ-MEAS-MSA-072],
    [EQ-MEAS-ILC-004], [REF-ISO-13528-2022].

"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.core._checks import seeded_generator
from uncertis.measurement.comparison.proficiency import Decision, classify_score
from uncertis.numerics.linalg import cholesky, solve_spd

__all__ = [
    "JointConsensus",
    "JointScore",
    "JointScoreStudy",
    "JointScores",
    "joint_consensus",
    "joint_score_study",
    "joint_scores",
    "shared_standard_covariance",
    "stated_covariance",
]

_NORMAL = NormalDist()
_SYMMETRY = 1e-12

Matrix = tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-MSA-070")
def _matrix(covariance: Sequence[Sequence[float]]) -> list[list[float]]:
    """Validate and symmetrise a covariance matrix.

    Args:
        covariance: Square array of the joint covariance of the results.

    Returns:
        The matrix as lists of floats, entries averaged with their mirror.

    Raises:
        ValueError: If the array is not square with at least two rows, a
            value is not finite, the matrix is not symmetric to a relative
            ``1e-12`` or a diagonal entry is not positive.

    References:
        [EQ-MEAS-MSA-070]. No mathematical equation is evaluated.

    """
    rows = [
        [require_finite_real(v, name="covariance") for v in row] for row in covariance
    ]
    n = len(rows)
    if n < 2 or any(len(row) != n for row in rows):
        raise ValueError("the covariance must be square with at least two rows")
    for i in range(n):
        if not rows[i][i] > 0.0:
            raise ValueError("the variances on the diagonal must be positive")
        for j in range(i):
            scale = 1.0 + abs(rows[i][j]) + abs(rows[j][i])
            if abs(rows[i][j] - rows[j][i]) > _SYMMETRY * scale:
                raise ValueError("the covariance must be symmetric")
            rows[i][j] = rows[j][i] = 0.5 * (rows[i][j] + rows[j][i])
    return rows


@_equation("EQ-MEAS-MSA-070")
def _vector(values: Sequence[float], n: int, name: str) -> list[float]:
    """Validate a vector of ``n`` finite reals.

    Args:
        values: The values.
        n: Required length.
        name: Name used in messages.

    Returns:
        The values as floats.

    Raises:
        ValueError: If the length differs from ``n`` or a value is not finite.

    References:
        [EQ-MEAS-MSA-070]. No mathematical equation is evaluated.

    """
    if len(values) != n:
        raise ValueError(f"{name} needs one value per laboratory ({n})")
    return [require_finite_real(v, name=name) for v in values]


@_equation("EQ-MEAS-ILC-001")
@_equation("EQ-MEAS-MSA-070")
@_scientific_method(
    "uncertis.stated_covariance",
    operation="measurement.comparison.joint_covariance_construction",
)
def stated_covariance(
    u: Sequence[float], correlation: Sequence[Sequence[float]] | None = None
) -> Matrix:
    """Return the joint covariance ``U = D R D`` of stated uncertainties.

    Args:
        u: Stated standard uncertainties, positive.
        correlation: Correlation matrix ``R`` of the stated errors, with a
            unit diagonal and entries in ``[-1, 1]``; ``None`` is the
            identity.

    Returns:
        ``U_ij = u_i u_j R_ij``. Positive definiteness is not checked here;
        the consumers refuse a matrix that is not.

    Raises:
        ValueError: If an uncertainty is not positive or ``R`` is not
            square, symmetric, with unit diagonal and entries in ``[-1, 1]``.

    Equation:
        [EQ-MEAS-MSA-070].

    References:
        [EQ-MEAS-ILC-001].

    """
    us = [require_finite_real(v, name="u") for v in u]
    n = len(us)
    if n < 2 or any(not v > 0.0 for v in us):
        raise ValueError("at least two positive stated uncertainties are required")
    if correlation is None:
        return tuple(
            tuple(us[i] * us[i] if i == j else 0.0 for j in range(n)) for i in range(n)
        )
    r = [
        [require_finite_real(v, name="correlation") for v in row] for row in correlation
    ]
    if len(r) != n or any(len(row) != n for row in r):
        raise ValueError("the correlation matrix must match the uncertainties")
    for i in range(n):
        if abs(r[i][i] - 1.0) > _SYMMETRY:
            raise ValueError("the correlation matrix needs a unit diagonal")
        for j in range(i):
            if abs(r[i][j] - r[j][i]) > _SYMMETRY or abs(r[i][j]) > 1.0:
                raise ValueError("correlations must be symmetric and within [-1, 1]")
    return tuple(tuple(us[i] * us[j] * r[i][j] for j in range(n)) for i in range(n))


@_equation("EQ-MEAS-ILC-001")
@_equation("EQ-MEAS-MSA-070")
@_scientific_method(
    "uncertis.shared_standard_covariance",
    operation="measurement.comparison.joint_covariance_construction",
)
def shared_standard_covariance(
    u_own: Sequence[float],
    shared: Mapping[Hashable, float],
    groups: Sequence[Hashable | None],
) -> Matrix:
    """Return ``U`` for laboratories that share reference standards.

    Laboratory ``i`` reports ``x_i = mu + e_i + s_g(i)`` where ``e_i`` is its
    own error of standard uncertainty ``u_own[i]`` and ``s_g`` is the error
    of the standard shared by group ``g``, of standard uncertainty
    ``shared[g]``, common to every laboratory of the group. A laboratory
    with group ``None`` shares nothing.

    Args:
        u_own: Own standard uncertainties, positive.
        shared: Standard uncertainty of the shared standard of each group,
            non-negative.
        groups: Group label of each laboratory (``None`` for none).

    Returns:
        ``U_ii = u_own_i^2 + shared[g(i)]^2`` and ``U_ij = shared[g]^2`` for
        two laboratories of the group ``g``.

    Raises:
        ValueError: If the lengths differ, a group has no entry in
            ``shared`` or an uncertainty is invalid.

    Equation:
        [EQ-MEAS-MSA-070].

    References:
        [EQ-MEAS-ILC-001].

    """
    own = [require_finite_real(v, name="u_own") for v in u_own]
    n = len(own)
    if n < 2 or len(groups) != n or any(not v > 0.0 for v in own):
        raise ValueError("one positive own uncertainty and one group per laboratory")
    var: dict[Hashable, float] = {}
    for g in groups:
        if g is None:
            continue
        if g not in shared:
            raise ValueError("every group needs a shared uncertainty")
        s = require_finite_real(shared[g], name="shared")
        if s < 0.0:
            raise ValueError("shared uncertainties must not be negative")
        var[g] = s * s
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            gi = groups[i]
            common = var[gi] if gi is not None and gi == groups[j] else 0.0
            row.append(own[i] * own[i] + common if i == j else common)
        rows.append(tuple(row))
    return tuple(rows)


@dataclass(frozen=True)
class JointConsensus:
    """Generalized-least-squares consensus under a joint covariance.

    Attributes:
        mu: ``1' S^-1 x / 1' S^-1 1``.
        u_mu: ``1 / sqrt(1' S^-1 1)``.
        weights: ``S^-1 1 / 1' S^-1 1``; they sum to one and may be negative.
        precision: ``1' S^-1 1``.
        tau2: Between-laboratory variance added to the diagonal.
        covariance: ``S = U + tau^2 I``.
        cov_with_results: ``cov(x_i, mu)``; every entry equals ``u_mu^2``.

    References:
        [EQ-MEAS-MSA-070].

    """

    mu: float
    u_mu: float
    weights: tuple[float, ...]
    precision: float
    tau2: float
    covariance: Matrix
    cov_with_results: tuple[float, ...]


@_equation("EQ-MEAS-MSA-070")
def _model(covariance: Sequence[Sequence[float]], tau2: float) -> list[list[float]]:
    """Return ``S = U + tau^2 I`` after validation.

    Args:
        covariance: Joint covariance ``U`` of the stated uncertainties.
        tau2: Between-laboratory variance, non-negative.

    Returns:
        ``S`` as lists of floats.

    Raises:
        ValueError: If ``U`` is invalid or ``tau2`` is negative.

    References:
        [EQ-MEAS-MSA-070]. No mathematical equation is evaluated.

    """
    t = require_finite_real(tau2, name="tau2")
    if t < 0.0:
        raise ValueError("tau2 must not be negative")
    s = _matrix(covariance)
    for i in range(len(s)):
        s[i][i] += t
    return s


@_equation("EQ-MEAS-MSA-070")
def _precision_weights(s: list[list[float]]) -> tuple[list[float], float]:
    """Return the normalized weights and ``1' S^-1 1`` of a covariance.

    Args:
        s: The positive-definite covariance ``S``.

    Returns:
        ``(S^-1 1 / 1' S^-1 1, 1' S^-1 1)``.

    Raises:
        ValueError: If ``S`` is not positive definite.

    References:
        [EQ-MEAS-MSA-070]. No mathematical equation is evaluated.

    """
    n = len(s)
    g = solve_spd(tuple(tuple(r) for r in s), (1.0,) * n)
    total = math.fsum(g)
    if not total > 0.0:
        raise ValueError("the covariance is not positive definite")
    return [v / total for v in g], total


@_equation("EQ-MEAS-ILC-001")
@_equation("EQ-MEAS-MSA-070")
@_scientific_method(
    "uncertis.joint_consensus",
    operation="measurement.comparison.correlated_consensus_value",
)
def joint_consensus(
    x: Sequence[float], covariance: Sequence[Sequence[float]], *, tau2: float = 0.0
) -> JointConsensus:
    """Return the generalized-least-squares consensus of correlated results.

    ``x ~ N(mu 1, S)`` with ``S = U + tau^2 I``. The estimator
    ``mu = 1' S^-1 x / 1' S^-1 1`` has variance ``1 / 1' S^-1 1`` and, for
    every laboratory, ``cov(x_i, mu) = (S S^-1 1)_i / 1' S^-1 1 = 1 / 1' S^-1
    1`` (derived here).

    Args:
        x: Reported values.
        covariance: Joint covariance ``U`` of the stated uncertainties.
        tau2: Between-laboratory (dark) variance, 0 by default.

    Returns:
        The consensus with its weights and covariances; with a diagonal
        ``U`` it is the inverse-variance weighted mean of
        :func:`uncertis.measurement.consensus_value` for the same ``tau2``.

    Raises:
        ValueError: If the inputs are invalid or ``S`` is not positive
            definite.

    Equation:
        [EQ-MEAS-MSA-070].

    References:
        [EQ-MEAS-ILC-001].

    """
    s = _model(covariance, tau2)
    xs = _vector(x, len(s), "x")
    w, total = _precision_weights(s)
    mu = math.fsum(a * b for a, b in zip(w, xs, strict=True))
    var_mu = 1.0 / total
    return JointConsensus(
        mu=mu,
        u_mu=math.sqrt(var_mu),
        weights=tuple(w),
        precision=total,
        tau2=float(tau2),
        covariance=tuple(tuple(r) for r in s),
        cov_with_results=(var_mu,) * len(s),
    )


@dataclass(frozen=True)
class JointScore:
    """Scores of one laboratory against the assigned value.

    Attributes:
        index: Position of the laboratory.
        deviation: ``x_i - x_pt``.
        covariance: ``cov(x_i, x_pt)`` removed from the variance.
        variance: ``Var(x_i - x_pt)`` used in ``zeta`` and ``E_n``.
        z: ``deviation / sigma_pt``.
        zeta: ``deviation / sqrt(variance)`` (``nan`` if ``variance`` is not
            positive).
        e_n: ``deviation / (k sqrt(variance))``, equal to ``zeta / k``.
        z_decision: Band of ``z``.
        zeta_decision: Band of ``zeta`` (``None`` if undefined).

    References:
        [EQ-MEAS-MSA-071].

    """

    index: int
    deviation: float
    covariance: float
    variance: float
    z: float
    zeta: float
    e_n: float
    z_decision: Decision
    zeta_decision: Decision | None


@dataclass(frozen=True)
class JointScores:
    """Scores of all laboratories against one assigned value.

    Attributes:
        kind: ``"gls"``, ``"weights"`` or ``"external"``.
        assigned: The assigned value ``x_pt``.
        u_assigned: Its standard uncertainty.
        sigma_pt: Standard deviation for proficiency assessment.
        coverage_factor: ``k`` of ``E_n``.
        include_dark: Whether ``tau^2`` is part of the variance of a
            laboratory's own result in the denominator.
        weights: Weights of the assigned value (``None`` if external).
        scores: One entry per laboratory.
        notes: Statements about laboratories whose variance is not positive.

    References:
        [EQ-MEAS-MSA-071].

    """

    kind: str
    assigned: float
    u_assigned: float
    sigma_pt: float
    coverage_factor: float
    include_dark: bool
    weights: tuple[float, ...] | None
    scores: tuple[JointScore, ...]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-ILC-004")
@_equation("EQ-MEAS-MSA-071")
@_source("REF-ISO-13528-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.joint_scores", operation="measurement.comparison.proficiency_score"
)
def joint_scores(
    x: Sequence[float],
    covariance: Sequence[Sequence[float]],
    sigma_pt: float,
    *,
    tau2: float = 0.0,
    include_dark: bool = False,
    coverage_factor: float = 2.0,
    weights: Sequence[float] | None = None,
    assigned: float | None = None,
    u_assigned: float | None = None,
    cov_with_assigned: Sequence[float] | None = None,
    warning: float = 2.0,
    action: float = 3.0,
) -> JointScores:
    """Compute ``z``, ``zeta`` and ``E_n`` of every laboratory.

    The assigned value is, in this order of precedence, an external value
    (``assigned`` with ``u_assigned`` and the covariances ``cov_with_assigned``
    of the results with it, zero by default), a linear consensus
    ``a' x`` with the given ``weights`` summing to one, or the
    generalized-least-squares consensus. For ``x_pt = a' x`` the covariance of
    laboratory ``i`` with it is ``(S a)_i`` and ``u(x_pt)^2 = a' S a``, with
    ``S = U + tau^2 I``; for the generalized-least-squares weights both are
    ``1 / 1' S^-1 1``. The variance of the deviation is
    ``Var(x_i - x_pt) = U_ii (+ tau^2) + u(x_pt)^2 - 2 cov(x_i, x_pt)``
    (derived here); ``(+ tau^2)`` is added when ``include_dark`` is set.

    Args:
        x: Reported values.
        covariance: Joint covariance ``U`` of the stated uncertainties.
        sigma_pt: Standard deviation for proficiency assessment, positive.
        tau2: Between-laboratory variance on the diagonal of ``S``.
        include_dark: Add ``tau^2`` to the variance of the own result in the
            denominator; set it for the exact variance of the deviation
            under the model, leave it unset for the stated-uncertainty
            convention of :func:`uncertis.measurement.proficiency_scores`.
        coverage_factor: ``k`` of ``E_n``.
        weights: Weights of a linear consensus, summing to one.
        assigned: External assigned value.
        u_assigned: Its standard uncertainty.
        cov_with_assigned: ``cov(x_i, x_pt)`` of each result with it.
        warning: Largest ``|score|`` that is satisfactory.
        action: Smallest ``|score|`` that is unsatisfactory.

    Returns:
        The scores; a laboratory whose variance is not positive keeps its
        ``z`` and has ``nan`` for ``zeta`` and ``E_n``, with a note.

    Raises:
        ValueError: If an input is invalid, the assigned value is stated
            incompletely or the weights do not sum to one.

    Equation:
        [EQ-MEAS-MSA-071].

    References:
        [EQ-MEAS-ILC-004], [REF-ISO-13528-2022].

    """
    s = _model(covariance, tau2)
    n = len(s)
    xs = _vector(x, n, "x")
    sp = require_finite_real(sigma_pt, name="sigma_pt")
    k = require_finite_real(coverage_factor, name="coverage_factor")
    if not (sp > 0.0 and k > 0.0):
        raise ValueError("sigma_pt and the coverage factor must be positive")
    dark = float(tau2) if include_dark else 0.0
    if assigned is not None:
        if weights is not None:
            raise ValueError("state an external assigned value or weights, not both")
        if u_assigned is None:
            raise ValueError("an external assigned value needs u_assigned")
        kind = "external"
        x_pt = require_finite_real(assigned, name="assigned")
        u_pt2 = require_finite_real(u_assigned, name="u_assigned") ** 2
        c = (
            [0.0] * n
            if cov_with_assigned is None
            else _vector(cov_with_assigned, n, "cov_with_assigned")
        )
        w: list[float] | None = None
    else:
        if u_assigned is not None or cov_with_assigned is not None:
            raise ValueError("u_assigned and cov_with_assigned need an assigned value")
        if weights is None:
            kind = "gls"
            w, total = _precision_weights(s)
            u_pt2 = 1.0 / total
            c = [u_pt2] * n
        else:
            kind = "weights"
            w = _vector(weights, n, "weights")
            if abs(math.fsum(w) - 1.0) > 1e-12:
                raise ValueError("the weights must sum to one")
            c = [math.fsum(s[i][j] * w[j] for j in range(n)) for i in range(n)]
            u_pt2 = math.fsum(a * b for a, b in zip(w, c, strict=True))
        x_pt = math.fsum(a * b for a, b in zip(w, xs, strict=True))
    out = []
    notes = []
    for i in range(n):
        d = xs[i] - x_pt
        var = s[i][i] - float(tau2) + dark + u_pt2 - 2.0 * c[i]
        if var > 0.0:
            root = math.sqrt(var)
            zeta = d / root
            e_n = d / (k * root)
            zd: Decision | None = classify_score(zeta, warning=warning, action=action)
        else:
            zeta = e_n = math.nan
            zd = None
            notes.append(
                f"laboratory {i}: the variance of the deviation is not positive"
            )
        z = d / sp
        out.append(
            JointScore(
                index=i,
                deviation=d,
                covariance=c[i],
                variance=var,
                z=z,
                zeta=zeta,
                e_n=e_n,
                z_decision=classify_score(z, warning=warning, action=action),
                zeta_decision=zd,
            )
        )
    return JointScores(
        kind=kind,
        assigned=x_pt,
        u_assigned=math.sqrt(u_pt2),
        sigma_pt=sp,
        coverage_factor=k,
        include_dark=include_dark,
        weights=None if w is None else tuple(w),
        scores=tuple(out),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class JointScoreStudy:
    """Seeded coverage of ``|zeta|`` for the joint and the independent formula.

    Attributes:
        replications: Number of simulated data sets.
        level: Nominal coverage of ``|zeta| <= quantile``.
        quantile: Normal quantile ``z_((1 + level) / 2)``.
        coverage_joint: Coverage per laboratory with the covariance of the
            laboratory with the consensus in the variance.
        coverage_independent: Coverage per laboratory for the analyst who
            ignores the covariance (inverse-variance weights from the
            diagonal, denominator ``sqrt(U_ii + u_b^2)`` with the
            independent uncertainty ``u_b`` of that consensus).
        se: Standard error ``sqrt(p (1 - p) / replications)`` at the nominal
            level, common to all entries.
        mean_zeta_joint: Mean of the joint ``zeta`` per laboratory.
        sd_zeta_joint: Standard deviation of the joint ``zeta`` per
            laboratory.
        seed: Seed of the generator.

    References:
        [EQ-MEAS-MSA-072].

    """

    replications: int
    level: float
    quantile: float
    coverage_joint: tuple[float, ...]
    coverage_independent: tuple[float, ...]
    se: float
    mean_zeta_joint: tuple[float, ...]
    sd_zeta_joint: tuple[float, ...]
    seed: int


@_equation("EQ-MEAS-MSA-071")
@_equation("EQ-MEAS-MSA-072")
@_scientific_method(
    "uncertis.joint_score_study",
    operation="measurement.comparison.score_coverage_study",
)
def joint_score_study(
    covariance: Sequence[Sequence[float]],
    *,
    assumed_covariance: Sequence[Sequence[float]] | None = None,
    replications: int = 4000,
    level: float = 0.95,
    seed: int = 1,
) -> JointScoreStudy:
    """Simulate results and measure the coverage of the ``zeta`` statistics.

    Results are drawn from ``N(0, Sigma_true)``; the scores use
    ``assumed_covariance`` (the true one by default, so that the joint
    ``zeta`` of every laboratory is standard normal, exactly). The
    consensus weights do not depend on the data, so each replication costs
    one matrix-vector product.

    Args:
        covariance: True covariance of the results.
        assumed_covariance: Covariance the analyst uses (default: true).
        replications: Number of simulated data sets.
        level: Nominal coverage.
        seed: Seed of ``random.Random``.

    Returns:
        Coverage of ``|zeta| <= z_((1 + level) / 2)`` per laboratory for the
        joint and the independent formula, with moments of the joint
        ``zeta``.

    Raises:
        ValueError: If a matrix is invalid, the sizes differ or
            ``replications`` is below 2.

    Equation:
        [EQ-MEAS-MSA-072].

    References:
        [EQ-MEAS-MSA-071].

    """
    p = require_probability(level, name="level")
    if replications < 2:
        raise ValueError("replications must be at least 2")
    true = _matrix(covariance)
    n = len(true)
    assumed = true if assumed_covariance is None else _matrix(assumed_covariance)
    if len(assumed) != n:
        raise ValueError("the covariances must have the same size")
    chol = cholesky(tuple(tuple(r) for r in true))
    w, total = _precision_weights(assumed)
    var_j = [assumed[i][i] - 1.0 / total for i in range(n)]
    if any(not v > 0.0 for v in var_j):
        raise ValueError("a laboratory has a non-positive deviation variance")
    inv_d = [1.0 / assumed[i][i] for i in range(n)]
    sum_d = math.fsum(inv_d)
    w_b = [v / sum_d for v in inv_d]
    var_b = [assumed[i][i] + 1.0 / sum_d for i in range(n)]
    q = _NORMAL.inv_cdf(0.5 + p / 2.0)
    rng = seeded_generator(seed)
    hit_j = [0] * n
    hit_b = [0] * n
    s1 = [0.0] * n
    s2 = [0.0] * n
    for _ in range(replications):
        e = [rng.gauss(0.0, 1.0) for _ in range(n)]
        x = [math.fsum(chol[i][j] * e[j] for j in range(i + 1)) for i in range(n)]
        mu = math.fsum(a * b for a, b in zip(w, x, strict=True))
        mu_b = math.fsum(a * b for a, b in zip(w_b, x, strict=True))
        for i in range(n):
            zj = (x[i] - mu) / math.sqrt(var_j[i])
            zb = (x[i] - mu_b) / math.sqrt(var_b[i])
            hit_j[i] += abs(zj) <= q
            hit_b[i] += abs(zb) <= q
            s1[i] += zj
            s2[i] += zj * zj
    r = replications
    mean = [v / r for v in s1]
    sd = [math.sqrt(max(s2[i] - r * mean[i] ** 2, 0.0) / (r - 1)) for i in range(n)]
    return JointScoreStudy(
        replications=r,
        level=p,
        quantile=q,
        coverage_joint=tuple(h / r for h in hit_j),
        coverage_independent=tuple(h / r for h in hit_b),
        se=math.sqrt(p * (1.0 - p) / r),
        mean_zeta_joint=tuple(mean),
        sd_zeta_joint=tuple(sd),
        seed=seed,
    )
