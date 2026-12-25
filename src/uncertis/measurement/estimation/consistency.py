"""Generalized least squares fusion and consistency checks of the model.

Estimates that share a calibration, a reference or a drift have correlated
errors; averaging them as if they were independent claims a variance that
the data cannot support. This module keeps the correlation and then asks
whether the data agree with the model that was assumed:

- BLUE and generalized least squares of one or several quantities from
  measurements with a full covariance (dense or ``CovarianceLike``, or the
  covariance of a source graph), with the chi-square statistic and the Birge
  ratio [EQ-MEAS-FUS-007];
- normalized residuals and a leave-one-out check that flag a sensor that
  disagrees with the others, with the decision threshold stated
  [EQ-MEAS-FUS-008];
- a small linear Kalman filter kept local (``filtering`` is a higher layer),
  and the NIS and NEES consistency tests with their chi-square bounds
  [EQ-MEAS-FUS-009];
- elimination of nuisance parameters from an information matrix by the Schur
  complement, checked against the inverse of the marginal covariance block
  [EQ-MEAS-FUS-010].

References:
    [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001], [REF-BIRGE-1932],
    [REF-GOLUB-VANLOAN-2013], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.core._dense import symmetric_part as _sym
from uncertis.measurement.estimation._shared import vec as _vec
from uncertis.numerics.linalg import (
    as_covariance_like,
    cholesky,
    inverse_spd,
    matmul,
    matvec,
    solve_lower,
    solve_spd,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector
from uncertis.stats.inference.testing.sampling_distributions import chi_square_sf
from uncertis.uq import SourceGraph, source_graph_covariance

__all__ = [
    "ConsistencyTest",
    "GlsFusion",
    "InconsistencyScreen",
    "KalmanRun",
    "NuisanceElimination",
    "chi_square_quantile",
    "eliminate_nuisance",
    "gls_fusion",
    "gls_fusion_from_source_graph",
    "linear_kalman_filter",
    "nees_statistics",
    "nees_test",
    "nis_statistics",
    "nis_test",
    "normalized_statistics_test",
    "screen_inconsistent",
]


@_equation("EQ-MEAS-FUS-007")
def _dense(covariance: object, name: str = "covariance") -> Matrix:
    """Return a symmetric positive-definite covariance as a dense matrix.

    Args:
        covariance: Nested sequence, ``CovarianceLike`` or covariance factor.
        name: Name used in diagnostics.

    Returns:
        The dense matrix as a tuple of tuples of floats.

    Raises:
        ValueError: If the matrix is not positive definite. A singular
            covariance needs a support-aware treatment and is refused.

    References:
        [EQ-MEAS-FUS-007]. No mathematical equation is evaluated.

    """
    like = as_covariance_like(covariance)
    rows = tuple(tuple(float(v) for v in row) for row in like.to_dense())
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError(f"{name} must be finite")
    try:
        cholesky(rows)
    except ValueError as error:
        raise ValueError(
            f"{name} must be positive definite; a singular covariance needs "
            "a support-aware treatment"
        ) from error
    return rows


@_equation("EQ-MEAS-FUS-007")
def _design(design: Sequence[Sequence[float]] | None, n: int) -> Matrix:
    """Validate the design matrix, defaulting to one common quantity.

    Args:
        design: ``n x p`` matrix or ``None`` for a column of ones.
        n: Number of measurements.

    Returns:
        The design matrix.

    Raises:
        ValueError: If it is ragged, not finite or has the wrong row count.

    References:
        [EQ-MEAS-FUS-007]. No mathematical equation is evaluated.

    """
    if design is None:
        return tuple((1.0,) for _ in range(n))
    rows = tuple(tuple(float(v) for v in row) for row in design)
    if len(rows) != n or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError(f"design must be {n} x p with p >= 1")
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError("design must be finite")
    return rows


@_equation("EQ-MEAS-FUS-009")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.chi_square_quantile", operation="stats.distribution.quantile"
)
def chi_square_quantile(probability: float, degrees_of_freedom: float) -> float:
    """Return the chi-square quantile by bisection on the upper tail.

    Args:
        probability: Cumulative probability in ``(0, 1)``.
        degrees_of_freedom: Positive degrees of freedom (may be fractional).

    Returns:
        ``x`` with ``P(X <= x) = probability`` to about 1e-13 relative.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-MEAS-FUS-009].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001]. The tail is
        ``uncertis.stats.inference.chi_square_sf``.

    """
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie in (0, 1)")
    if not degrees_of_freedom > 0.0:
        raise ValueError("degrees_of_freedom must be positive")
    target = 1.0 - probability
    low, high = 0.0, max(1.0, degrees_of_freedom)
    while chi_square_sf(high, degrees_of_freedom) > target:
        low, high = high, 2.0 * high
    for _ in range(200):
        mid = 0.5 * (low + high)
        if chi_square_sf(mid, degrees_of_freedom) > target:
            low = mid
        else:
            high = mid
        if high - low <= 1e-14 * high:
            break
    return 0.5 * (low + high)


@dataclass(frozen=True)
class GlsFusion:
    """Generalized least squares estimate with its consistency statistics.

    Attributes:
        estimate: BLUE of the quantities.
        covariance: ``(A' S^-1 A)^-1``, the covariance claimed by the model.
        weights: ``p x n`` weights ``W`` with ``estimate = W z``.
        residuals: ``z - A estimate``.
        whitened_residuals: ``L^-1 residuals`` for ``S = L L'``.
        chi_square: Sum of squared whitened residuals.
        degrees_of_freedom: ``n - p``.
        p_value: Upper tail of the chi-square law, ``nan`` without freedom.
        birge_ratio: ``sqrt(chi_square / dof)``, ``nan`` without freedom.
        scaled_covariance: ``covariance * max(1, birge_ratio^2)``; reported
            next to, never instead of, the model covariance.
        diagonal_estimate: The estimate that uses only ``diag(S)``.
        diagonal_claimed_covariance: The covariance that estimate would
            claim if the correlation were ignored.
        diagonal_true_covariance: Its covariance under the full ``S``.

    References:
        [EQ-MEAS-FUS-007], [REF-BIRGE-1932].

    """

    estimate: Vector
    covariance: Matrix
    weights: Matrix
    residuals: Vector
    whitened_residuals: Vector
    chi_square: float
    degrees_of_freedom: int
    p_value: float
    birge_ratio: float
    scaled_covariance: Matrix
    diagonal_estimate: Vector
    diagonal_claimed_covariance: Matrix
    diagonal_true_covariance: Matrix


@_equation("EQ-MEAS-FUS-007")
def _gls_core(z: Vector, a: Matrix, s: Matrix) -> tuple[Vector, Matrix, Matrix]:
    """Solve the GLS problem and return estimate, covariance and weights.

    Args:
        z: Measurements.
        a: Design matrix ``n x p``.
        s: Positive-definite covariance ``n x n``.

    Returns:
        ``(estimate, covariance, weights)``.

    Raises:
        ValueError: If ``A' S^-1 A`` is singular (not estimable).

    References:
        [EQ-MEAS-FUS-007]. Whitening by the Cholesky factor.

    """
    n, p = len(a), len(a[0])
    lower = cholesky(s)
    inv_cols = [
        solve_lower(lower, tuple(1.0 if i == j else 0.0 for i in range(n)))
        for j in range(n)
    ]
    linv = transpose(tuple(inv_cols))
    aw = matmul(linv, a)
    info = matmul(transpose(aw), aw)
    try:
        cov = inverse_spd(info)
    except ValueError as error:
        raise ValueError(
            "A' S^-1 A is singular: a quantity is not estimable from these data"
        ) from error
    weights = matmul(matmul(cov, transpose(aw)), linv)
    estimate = matvec(weights, z)
    assert len(estimate) == p
    return estimate, cov, weights


@_equation("EQ-MEAS-FUS-007")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_source("REF-BIRGE-1932", where=None, relation="background")
@_scientific_method(
    "uncertis.gls_fusion",
    operation="measurement.estimation.generalized_least_squares_fusion",
)
def gls_fusion(
    measurements: Sequence[float],
    covariance: object,
    design: Sequence[Sequence[float]] | None = None,
) -> GlsFusion:
    """Fuse correlated measurements by generalized least squares (BLUE).

    Model ``z = A x + e``, ``Var e = S`` known. With ``design=None`` every
    measurement observes one common quantity (the BLUE of a mean).

    Args:
        measurements: The ``n`` measured values.
        covariance: Full ``n x n`` covariance: nested sequence,
            ``CovarianceLike`` (for example ``LowRankPlusDiagonalCovariance``
            or a source-graph covariance) or a covariance factor.
        design: ``n x p`` matrix; ``None`` for a single quantity.

    Returns:
        The estimate, its model covariance, the weights, residuals, the
        chi-square statistic with ``n - p`` degrees of freedom and the Birge
        ratio. The covariance is the one claimed by the model; it is not
        rescaled silently.

    Raises:
        ValueError: If an input is invalid, the covariance is not positive
            definite or a quantity is not estimable.

    Equation:
        [EQ-MEAS-FUS-007].

    References:
        [REF-BIRGE-1932], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    z = _vec(measurements, "measurements")
    n = len(z)
    s = _dense(covariance)
    if len(s) != n:
        raise ValueError("covariance must be n x n for n measurements")
    a = _design(design, n)
    p = len(a[0])
    if p > n:
        raise ValueError("more quantities than measurements")
    estimate, cov, weights = _gls_core(z, a, s)
    fitted = matvec(a, estimate)
    resid = tuple(z[i] - fitted[i] for i in range(n))
    lower = cholesky(s)
    white = solve_lower(lower, resid)
    chi2 = math.fsum(w * w for w in white)
    dof = n - p
    p_value = chi_square_sf(chi2, dof) if dof > 0 else math.nan
    birge = math.sqrt(chi2 / dof) if dof > 0 else math.nan
    factor = max(1.0, birge * birge) if dof > 0 else 1.0
    scaled = tuple(tuple(factor * v for v in row) for row in cov)
    dvec = tuple(1.0 / s[i][i] for i in range(n))
    atd = tuple(tuple(a[i][j] * dvec[i] for i in range(n)) for j in range(p))
    claimed = inverse_spd(matmul(atd, a))
    dw = matmul(claimed, atd)
    d_true = matmul(matmul(dw, s), transpose(dw))
    d_true = tuple(
        tuple(0.5 * (d_true[i][j] + d_true[j][i]) for j in range(p)) for i in range(p)
    )
    return GlsFusion(
        estimate,
        cov,
        weights,
        resid,
        white,
        chi2,
        dof,
        p_value,
        birge,
        scaled,
        matvec(dw, z),
        claimed,
        d_true,
    )


@_equation("EQ-MEAS-FUS-007")
@_equation("EQ-MEAS-OBS-001")
@_equation("EQ-MEAS-SRC-001")
@_scientific_method(
    "uncertis.gls_fusion_from_source_graph",
    operation="measurement.fusion.combine_measurements",
)
def gls_fusion_from_source_graph(
    graph: SourceGraph,
    measurements: Sequence[float],
    design: Sequence[Sequence[float]] | None = None,
) -> GlsFusion:
    """Fuse measurements whose errors come from a shared source graph.

    The covariance ``D + F W F'`` of the graph keeps a shared reference or
    calibration as one latent error, so it is not averaged away by adding
    more observations that draw on it.

    Args:
        graph: Source graph; ``measurements`` follow ``graph.observation_ids``.
        measurements: Measured values in that order.
        design: ``n x p`` matrix; ``None`` for one common quantity.

    Returns:
        The :class:`GlsFusion` for the covariance of the graph.

    Raises:
        ValueError: If the lengths differ or the fusion is invalid.

    Equation:
        [EQ-MEAS-FUS-007].

    References:
        [EQ-MEAS-SRC-001], [EQ-MEAS-OBS-001].

    """
    cov = source_graph_covariance(graph)
    if len(tuple(measurements)) != cov.dimension:
        raise ValueError("one measurement per observation of the graph")
    return gls_fusion(measurements, cov, design)


@dataclass(frozen=True)
class InconsistencyScreen:
    """Result of the normalized-residual and leave-one-out checks.

    Attributes:
        normalized_residuals: ``r_i / sqrt((S - A P A')_ii)``, ``nan`` where
            the measurement has no residual freedom (leverage one).
        leave_one_out: ``(z_i - a_i x_(-i)) / sd`` with the estimate that
            leaves measurement ``i`` out; ``nan`` where the others do not
            determine every quantity.
        threshold: The explicit decision threshold on ``|statistic|``.
        threshold_rule: How the threshold was obtained.
        flagged: Indices with ``|leave_one_out| > threshold``.
        flagged_residual: Indices with ``|normalized residual| > threshold``.

    References:
        [EQ-MEAS-FUS-008].

    """

    normalized_residuals: Vector
    leave_one_out: Vector
    threshold: float
    threshold_rule: str
    flagged: tuple[int, ...]
    flagged_residual: tuple[int, ...]


@_equation("EQ-MEAS-FUS-008")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.screen_inconsistent",
    operation="measurement.estimation.inconsistency_screening",
)
def screen_inconsistent(
    measurements: Sequence[float],
    covariance: object,
    design: Sequence[Sequence[float]] | None = None,
    *,
    threshold: float | None = None,
    alpha: float = 0.05,
) -> InconsistencyScreen:
    """Flag measurements that disagree with the rest under the model.

    Both statistics are standard normal when the model (including the
    covariance, so a shared error that is modelled) holds. Shifts shared by
    all measurements are not detectable: they are absorbed by the estimate.

    Args:
        measurements: The measured values.
        covariance: Full covariance (dense or ``CovarianceLike``).
        design: ``n x p`` matrix; ``None`` for one common quantity.
        threshold: Decision threshold on ``|statistic|``. When ``None`` it is
            the two-sided Bonferroni normal quantile
            ``z_(1 - alpha / (2 n))`` for ``n`` measurements.
        alpha: Family-wise level used when ``threshold`` is ``None``.

    Returns:
        The statistics, the threshold with its rule and the flagged indices.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-008].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    known_number(alpha, "alpha")
    z = _vec(measurements, "measurements")
    n = len(z)
    s = _dense(covariance)
    if len(s) != n:
        raise ValueError("covariance must be n x n for n measurements")
    a = _design(design, n)
    p = len(a[0])
    if threshold is None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        limit = NormalDist().inv_cdf(1.0 - alpha / (2.0 * n))
        rule = f"Bonferroni two-sided normal quantile, alpha={alpha}, n={n}"
    else:
        limit = float(threshold)
        if not limit > 0.0:
            raise ValueError("threshold must be positive")
        rule = "supplied"
    est, cov, _ = _gls_core(z, a, s)
    fitted = matvec(a, est)
    apa = matmul(matmul(a, cov), transpose(a))
    normalized: list[float] = []
    for i in range(n):
        var_r = s[i][i] - apa[i][i]
        if var_r <= 1e-12 * s[i][i]:
            normalized.append(math.nan)
        else:
            normalized.append((z[i] - fitted[i]) / math.sqrt(var_r))
    loo: list[float] = []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        sub_s = tuple(tuple(s[r][c] for c in keep) for r in keep)
        sub_a = tuple(a[r] for r in keep)
        try:
            if len(keep) < p:
                raise ValueError("too few measurements")
            _, _, w = _gls_core(tuple(z[r] for r in keep), sub_a, sub_s)
        except ValueError:
            loo.append(math.nan)
            continue
        coeff = [0.0] * n
        coeff[i] = 1.0
        for col, j in enumerate(keep):
            coeff[j] = -math.fsum(a[i][k] * w[k][col] for k in range(p))
        var_d = math.fsum(
            coeff[r] * s[r][c] * coeff[c] for r in range(n) for c in range(n)
        )
        diff = math.fsum(coeff[r] * z[r] for r in range(n))
        loo.append(diff / math.sqrt(var_d))
    flagged = tuple(i for i, t in enumerate(loo) if abs(t) > limit)
    flagged_r = tuple(i for i, t in enumerate(normalized) if abs(t) > limit)
    return InconsistencyScreen(
        tuple(normalized), tuple(loo), limit, rule, flagged, flagged_r
    )


@dataclass(frozen=True)
class KalmanRun:
    """Output of :func:`linear_kalman_filter`.

    Attributes:
        innovations: ``v_k = z_k - H m_k^-``.
        innovation_covariances: ``S_k = H P_k^- H' + R``.
        predicted_means: ``m_k^-``.
        predicted_covariances: ``P_k^-``.
        filtered_means: ``m_k``.
        filtered_covariances: ``P_k``.

    References:
        [EQ-FILT-KF-001], [EQ-FILT-KF-002].

    """

    innovations: tuple[Vector, ...]
    innovation_covariances: tuple[Matrix, ...]
    predicted_means: tuple[Vector, ...]
    predicted_covariances: tuple[Matrix, ...]
    filtered_means: tuple[Vector, ...]
    filtered_covariances: tuple[Matrix, ...]


@_equation("EQ-FILT-KF-001")
@_equation("EQ-FILT-KF-002")
@_equation("EQ-FILT-KF-003")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where="Chapter 5", relation="background")
@_scientific_method(
    "uncertis.linear_kalman_filter", operation="measurement.estimation.state_filtering"
)
def linear_kalman_filter(
    transition: Sequence[Sequence[float]],
    observation: Sequence[Sequence[float]],
    process_covariance: Sequence[Sequence[float]],
    measurement_covariance: Sequence[Sequence[float]],
    initial_mean: Sequence[float],
    initial_covariance: Sequence[Sequence[float]],
    observations: Sequence[Sequence[float]],
) -> KalmanRun:
    """Run a time-invariant linear Kalman filter (predict, then update).

    ``filtering`` sits above this layer, so the small filter needed for the
    consistency tests is written here, in Joseph form.

    Args:
        transition: ``F``.
        observation: ``H``.
        process_covariance: ``Q``.
        measurement_covariance: ``R``.
        initial_mean: Mean of the state before the first prediction.
        initial_covariance: Covariance of that state.
        observations: One measurement vector per step.

    Returns:
        Innovations, their covariances and the predicted and filtered
        moments for every step.

    Raises:
        ValueError: If shapes disagree or ``S_k`` is not positive definite.

    Equation:
        [EQ-FILT-KF-001], [EQ-FILT-KF-002], [EQ-FILT-KF-003].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    f = tuple(tuple(float(v) for v in row) for row in transition)
    h = tuple(tuple(float(v) for v in row) for row in observation)
    q = _dense(process_covariance, "process_covariance")
    r = _dense(measurement_covariance, "measurement_covariance")
    mean = _vec(initial_mean, "initial_mean")
    cov = _dense(initial_covariance, "initial_covariance")
    nx = len(mean)
    if len(f) != nx or any(len(row) != nx for row in f) or len(q) != nx:
        raise ValueError("transition and process_covariance must be nx x nx")
    if len(h) != len(r) or any(len(row) != nx for row in h):
        raise ValueError("observation must be m x nx with R of size m")
    ident = tuple(tuple(1.0 if i == j else 0.0 for j in range(nx)) for i in range(nx))
    ht = transpose(h)
    out: dict[str, list[object]] = {k: [] for k in ("v", "s", "pm", "pc", "fm", "fc")}
    for obs in observations:
        y = _vec(obs, "observation")
        if len(y) != len(h):
            raise ValueError("each observation must have length m")
        pm = matvec(f, mean)
        pc = _sym(matmul(matmul(f, cov), transpose(f)))
        pc = tuple(tuple(pc[i][j] + q[i][j] for j in range(nx)) for i in range(nx))
        hp = matmul(h, pc)
        s = _sym(matmul(hp, ht))
        s = tuple(
            tuple(s[i][j] + r[i][j] for j in range(len(r))) for i in range(len(r))
        )
        hm = matvec(h, pm)
        v = tuple(y[i] - hm[i] for i in range(len(y)))
        gain = tuple(
            solve_spd(s, tuple(hp[i][c] for i in range(len(h)))) for c in range(nx)
        )
        update = matvec(gain, v)
        mean = tuple(pm[i] + update[i] for i in range(nx))
        kh = matmul(gain, h)
        imkh = tuple(
            tuple(ident[i][j] - kh[i][j] for j in range(nx)) for i in range(nx)
        )
        joseph = matmul(matmul(imkh, pc), transpose(imkh))
        krk = matmul(matmul(gain, r), transpose(gain))
        cov = _sym(
            tuple(tuple(joseph[i][j] + krk[i][j] for j in range(nx)) for i in range(nx))
        )
        for key, val in zip(
            ("v", "s", "pm", "pc", "fm", "fc"), (v, s, pm, pc, mean, cov), strict=True
        ):
            out[key].append(val)
    return KalmanRun(
        tuple(out["v"]),  # type: ignore[arg-type]
        tuple(out["s"]),  # type: ignore[arg-type]
        tuple(out["pm"]),  # type: ignore[arg-type]
        tuple(out["pc"]),  # type: ignore[arg-type]
        tuple(out["fm"]),  # type: ignore[arg-type]
        tuple(out["fc"]),  # type: ignore[arg-type]
    )


@_equation("EQ-MEAS-FUS-009")
def _quadratic_statistics(
    vectors: Sequence[Sequence[float]], covariances: Sequence[Sequence[Sequence[float]]]
) -> tuple[float, ...]:
    """Return ``v' C^-1 v`` for each pair of vector and covariance.

    Args:
        vectors: Innovations or errors.
        covariances: Matching covariances.

    Returns:
        One non-negative statistic per step.

    Raises:
        ValueError: If the lengths differ or a covariance is not positive
            definite.

    References:
        [EQ-MEAS-FUS-009]. Computed by a Cholesky solve.

    """
    if len(vectors) != len(covariances) or not vectors:
        raise ValueError("need one covariance per vector, at least one pair")
    stats: list[float] = []
    for vec, cov in zip(vectors, covariances, strict=True):
        v = _vec(vec, "vector")
        c = _dense(cov)
        if len(c) != len(v):
            raise ValueError("covariance and vector sizes differ")
        white = solve_lower(cholesky(c), v)
        stats.append(math.fsum(w * w for w in white))
    return tuple(stats)


@_equation("EQ-MEAS-FUS-009")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
def nis_statistics(
    innovations: Sequence[Sequence[float]],
    innovation_covariances: Sequence[Sequence[Sequence[float]]],
) -> tuple[float, ...]:
    """Return the normalized innovation squared ``v' S^-1 v`` per step.

    Args:
        innovations: ``v_k``.
        innovation_covariances: ``S_k``.

    Returns:
        The NIS values; each is ``chi2(m)`` for a consistent filter whose
        innovations are Gaussian.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-009].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    return _quadratic_statistics(innovations, innovation_covariances)


@_equation("EQ-MEAS-FUS-009")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.nees_statistics", operation="uq.consistency.normalized_error_statistic"
)
def nees_statistics(
    errors: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
) -> tuple[float, ...]:
    """Return the normalized estimation error squared ``e' P^-1 e`` per step.

    Needs the true state, so it applies to simulations and to references that
    are known; it is not computable from field data alone.

    Args:
        errors: ``x_k - m_k`` with the true state ``x_k``.
        covariances: The filter covariances ``P_k``.

    Returns:
        The NEES values; each is ``chi2(n_x)`` for a consistent filter.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-009].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    return _quadratic_statistics(errors, covariances)


@dataclass(frozen=True)
class ConsistencyTest:
    """Two-sided chi-square bounds for an average NIS or NEES.

    Attributes:
        mean: Average of the statistics.
        lower: Lower bound of the acceptance interval for the average.
        upper: Upper bound of the acceptance interval for the average.
        consistent: ``lower <= mean <= upper``.
        dimension: Degrees of freedom of one statistic.
        samples: Number of statistics averaged.
        effective_samples: Sample size used in the bounds.
        alpha: Two-sided level.
        lag1_autocorrelation: Sample lag-1 autocorrelation of the statistics
            (``nan`` for fewer than three values).
        suggested_effective_samples: ``n (1 - r) / (1 + r)`` for ``r > 0``
            (an AR(1) rule of thumb); ``samples`` otherwise. Reported, never
            applied silently.

    References:
        [EQ-MEAS-FUS-009].

    """

    mean: float
    lower: float
    upper: float
    consistent: bool
    dimension: int
    samples: int
    effective_samples: float
    alpha: float
    lag1_autocorrelation: float
    suggested_effective_samples: float


@_equation("EQ-MEAS-FUS-009")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.normalized_statistics_test",
    operation="measurement.estimation.chi_square_consistency_test",
)
def normalized_statistics_test(
    statistics: Sequence[float],
    dimension: int,
    *,
    alpha: float = 0.05,
    effective_samples: float | None = None,
) -> ConsistencyTest:
    """Test the average of NIS or NEES values against chi-square bounds.

    For ``N`` independent statistics each ``chi2(d)`` the sum is
    ``chi2(N d)``, so the average lies in
    ``[chi2_(alpha/2)(N d) / N, chi2_(1 - alpha/2)(N d) / N]`` with
    probability ``1 - alpha``. Statistics of one run are serially dependent
    (NEES always, NIS only if the model is wrong), so the bounds are too
    narrow unless independent runs are pooled or ``effective_samples`` is
    supplied.

    Args:
        statistics: The NIS or NEES values.
        dimension: Degrees of freedom ``d`` of one statistic.
        alpha: Two-sided level in ``(0, 1)``.
        effective_samples: Sample size to use in the bounds; ``None`` uses
            the number of statistics (independence assumed).

    Returns:
        The average, the acceptance interval and the verdict.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-009].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    vals = _vec(statistics, "statistics")
    if dimension < 1:
        raise ValueError("dimension must be at least 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    n = len(vals)
    n_eff = float(n) if effective_samples is None else float(effective_samples)
    if not n_eff > 0.0:
        raise ValueError("effective_samples must be positive")
    mean = math.fsum(vals) / n
    lower = chi_square_quantile(alpha / 2.0, n_eff * dimension) / n_eff
    upper = chi_square_quantile(1.0 - alpha / 2.0, n_eff * dimension) / n_eff
    rho = math.nan
    suggested = float(n)
    if n >= 3:
        dev = [v - mean for v in vals]
        den = math.fsum(d * d for d in dev)
        if den > 0.0:
            rho = math.fsum(dev[i] * dev[i + 1] for i in range(n - 1)) / den
            if rho > 0.0:
                suggested = n * (1.0 - rho) / (1.0 + rho)
    return ConsistencyTest(
        mean,
        lower,
        upper,
        lower <= mean <= upper,
        dimension,
        n,
        n_eff,
        alpha,
        rho,
        suggested,
    )


@_equation("EQ-MEAS-FUS-009")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.nis_test", operation="uq.consistency.filter_consistency_test"
)
def nis_test(
    innovations: Sequence[Sequence[float]],
    innovation_covariances: Sequence[Sequence[Sequence[float]]],
    *,
    alpha: float = 0.05,
    effective_samples: float | None = None,
) -> ConsistencyTest:
    """Time-averaged NIS consistency test of a Kalman filter.

    Args:
        innovations: ``v_k``.
        innovation_covariances: ``S_k``.
        alpha: Two-sided level.
        effective_samples: Sample size for the bounds, if not the length.

    Returns:
        The :class:`ConsistencyTest` with ``dimension`` equal to the
        innovation length.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-009].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    stats = nis_statistics(innovations, innovation_covariances)
    return normalized_statistics_test(
        stats, len(innovations[0]), alpha=alpha, effective_samples=effective_samples
    )


@_equation("EQ-MEAS-FUS-009")
@_source("REF-BAR-SHALOM-LI-KIRUBARAJAN-2001", where=None, relation="background")
@_scientific_method(
    "uncertis.nees_test", operation="uq.consistency.filter_consistency_test"
)
def nees_test(
    errors: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
    *,
    alpha: float = 0.05,
    effective_samples: float | None = None,
) -> ConsistencyTest:
    """NEES consistency test of a filter against a known truth.

    Args:
        errors: ``x_k - m_k``.
        covariances: ``P_k``.
        alpha: Two-sided level.
        effective_samples: Sample size for the bounds, if not the length.

    Returns:
        The :class:`ConsistencyTest` with ``dimension`` equal to the state
        length.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-FUS-009].

    References:
        [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

    """
    stats = nees_statistics(errors, covariances)
    return normalized_statistics_test(
        stats, len(errors[0]), alpha=alpha, effective_samples=effective_samples
    )


@dataclass(frozen=True)
class NuisanceElimination:
    """Schur-complement elimination of nuisance parameters.

    Attributes:
        keep: Indices of the parameters of interest.
        nuisance: Indices eliminated.
        effective_information: ``I_kk - I_kn I_nn^-1 I_nk``.
        marginal_covariance: Inverse of the effective information, ``None``
            if that matrix is singular (the parameters of interest are not
            estimable with the nuisance parameters unknown).
        effective_eigenvalues: Ascending eigenvalues of the effective
            information; a zero shows a non-estimable direction.
        inverse_block: The ``keep`` block of ``I^-1``, ``None`` if the full
            information is singular.
        relative_discrepancy: ``max |marginal - inverse_block| / max |block|``,
            ``None`` if either is missing.

    References:
        [EQ-MEAS-FUS-010].

    """

    keep: tuple[int, ...]
    nuisance: tuple[int, ...]
    effective_information: Matrix
    marginal_covariance: Matrix | None
    effective_eigenvalues: Vector
    inverse_block: Matrix | None
    relative_discrepancy: float | None


@_equation("EQ-MEAS-FUS-010")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Sections 1.3 and 3.2.5",
    review="locator_checked",
    relation="background",
    note=(
        "Supports block elimination through a Schur complement. "
        "Information-matrix interpretation and nuisance parameterization are "
        "separate."
    ),
)
@_scientific_method(
    "uncertis.eliminate_nuisance",
    operation="measurement.estimation.nuisance_elimination",
)
def eliminate_nuisance(
    information: Sequence[Sequence[float]],
    keep: Sequence[int],
    *,
    singular_tolerance: float = 1e-12,
) -> NuisanceElimination:
    """Eliminate nuisance parameters from an information matrix.

    The nuisance block must be positive definite so that it can be
    inverted; otherwise the nuisance directions are themselves not estimable
    and an estimability and support check is needed instead.

    Args:
        information: Symmetric positive-semidefinite information matrix.
        keep: Distinct indices of the parameters of interest.
        singular_tolerance: The effective information is called singular if
            its smallest eigenvalue is at most this fraction of its largest
            (or of the largest diagonal entry of ``information`` when the
            effective information is zero).

    Returns:
        The effective information, the marginal covariance and the check
        against the inverse of the full information.

    Raises:
        ValueError: If the matrix is invalid, the indices are invalid or the
            nuisance block is not positive definite.

    Equation:
        [EQ-MEAS-FUS-010].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    known_number(singular_tolerance, "singular_tolerance")
    info = tuple(tuple(float(v) for v in row) for row in information)
    n = len(info)
    if not n or any(len(row) != n for row in info):
        raise ValueError("information must be a non-empty square matrix")
    scale = max(abs(v) for row in info for v in row)
    if any(
        abs(info[i][j] - info[j][i]) > 1e-12 * max(scale, 1e-300)
        for i in range(n)
        for j in range(i)
    ):
        raise ValueError("information must be symmetric")
    kept = tuple(int(i) for i in keep)
    if not kept or len(set(kept)) != len(kept) or any(not 0 <= i < n for i in kept):
        raise ValueError("keep must be distinct valid indices")
    nuis = tuple(i for i in range(n) if i not in kept)
    if not nuis:
        eff = tuple(tuple(info[i][j] for j in kept) for i in kept)
    else:
        i_nn = tuple(tuple(info[i][j] for j in nuis) for i in nuis)
        try:
            cholesky(i_nn)
        except ValueError as error:
            raise ValueError(
                "nuisance block is not positive definite: use an estimability "
                "and support check instead of the Schur complement"
            ) from error
        i_kk = tuple(tuple(info[i][j] for j in kept) for i in kept)
        i_kn = tuple(tuple(info[i][j] for j in nuis) for i in kept)
        solved = [solve_spd(i_nn, i_kn[r]) for r in range(len(kept))]
        correction = tuple(
            tuple(
                math.fsum(i_kn[a][c] * solved[b][c] for c in range(len(nuis)))
                for b in range(len(kept))
            )
            for a in range(len(kept))
        )
        eff = _sym(
            tuple(
                tuple(i_kk[a][b] - correction[a][b] for b in range(len(kept)))
                for a in range(len(kept))
            )
        )
    eigenvalues, _ = symmetric_eigen(eff)
    top = max(max(abs(e) for e in eigenvalues), 0.0)
    reference = top if top > 0.0 else max(info[i][i] for i in range(n))
    singular = eigenvalues[0] <= singular_tolerance * reference
    marginal = None if singular else inverse_spd(eff)
    block: Matrix | None = None
    try:
        full = inverse_spd(info)
        block = tuple(tuple(full[i][j] for j in kept) for i in kept)
    except ValueError:
        block = None
    discrepancy: float | None = None
    if marginal is not None and block is not None:
        top_block = max(abs(v) for row in block for v in row)
        discrepancy = max(
            abs(marginal[i][j] - block[i][j])
            for i in range(len(kept))
            for j in range(len(kept))
        ) / max(top_block, 1e-300)
    return NuisanceElimination(
        kept, nuis, eff, marginal, tuple(eigenvalues), block, discrepancy
    )
