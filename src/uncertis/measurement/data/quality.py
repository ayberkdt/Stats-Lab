"""Data quality and provenance for measured series.

Real measurements arrive with gaps, shared calibrations, clocks that drift,
spikes and stuck sensors. This module keeps the raw values and adds what an
analysis needs to use them honestly:

- linear interpolation with the covariance ``A Sigma A^T`` and a shared
  calibration term that no resampling averages away [EQ-MEAS-QC-001];
- the offset and drift between two clocks from synchronization anchors,
  with their covariance, and aligned timestamps with their uncertainty
  [EQ-MEAS-QC-002];
- robust scales (scaled MAD, Qn and Sn) with a defined result when all of
  them are zero, and the Huber M-estimate of location with its standard
  error [EQ-MEAS-QC-003], [EQ-MEAS-QC-004];
- pairwise-complete correlations and a check that refuses a matrix that is
  not positive semidefinite [EQ-MEAS-QC-005];
- quality flags under a versioned policy: a flag is evidence attached to a
  record, never a deletion;
- a processing lineage: steps with input and output digests, a directed
  acyclic graph serialized as canonical JSON with a schema version and a
  SHA-256 digest [EQ-MEAS-QC-006].

References:
    [REF-POSSOLO-2015], [REF-HUBER-1964], [REF-ROUSSEEUW-CROUX-1993],
    [REF-W3C-PROV-2013].

"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least, known_number
from uncertis.measurement.comparison.agreement import _correlation
from uncertis.numerics.linalg import symmetric_eigen

__all__ = [
    "LINEAGE_SCHEMA_VERSION",
    "ClockAlignment",
    "CovarianceCheck",
    "HuberLocation",
    "InterpolatedSeries",
    "Lineage",
    "PairwiseCorrelation",
    "ProcessingStep",
    "QualityFlag",
    "QualityPolicy",
    "RobustScale",
    "check_covariance",
    "content_digest",
    "fit_clock",
    "huber_location",
    "interpolate_with_covariance",
    "pairwise_correlation",
    "quality_flags",
    "robust_scale",
]

LINEAGE_SCHEMA_VERSION = 1
_MAD_CONSTANT = 1.4826
_SN_CONSTANT = 1.1926
_QN_CONSTANT = 2.2219

Matrix = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class InterpolatedSeries:
    """Linearly interpolated values with their full covariance.

    Attributes:
        times: Interpolation times.
        values: Interpolated values.
        covariance: ``A Sigma A^T + u_shared^2 1 1^T``.
        weights: Interpolation matrix ``A``.
        shared_variance: Variance of the shared calibration term, present
            unchanged in every entry of the covariance.

    References:
        [EQ-MEAS-QC-001]. No mathematical equation is evaluated.

    """

    times: tuple[float, ...]
    values: tuple[float, ...]
    covariance: Matrix
    weights: Matrix
    shared_variance: float


@_equation("EQ-MEAS-QC-001")
@_scientific_method(
    "uncertis.interpolate_with_covariance",
    operation="measurement.quality.interpolate_series_covariance",
)
def interpolate_with_covariance(
    times: Sequence[float],
    values: Sequence[float],
    covariance: Sequence[Sequence[float]],
    new_times: Sequence[float],
    *,
    shared_variance: float = 0.0,
    max_gap: float | None = None,
) -> InterpolatedSeries:
    """Interpolate linearly and propagate the covariance.

    Args:
        times: Strictly increasing sample times.
        values: Sample values.
        covariance: Covariance of the sample values (without the shared
            term).
        new_times: Times to interpolate at, inside ``[times[0], times[-1]]``.
        shared_variance: Variance of a calibration term shared by all
            samples.
        max_gap: Largest sample spacing across which interpolation is
            allowed; ``None`` for no limit.

    Returns:
        The interpolated series; its values are dependent, not new
        independent measurements.

    Raises:
        ValueError: If a new time is outside the samples (no extrapolation)
            or falls in a gap wider than ``max_gap``.

    References:
        [EQ-MEAS-QC-001].

    """
    if max_gap is not None:
        known_number(max_gap, "max_gap")
    t = [require_finite_real(v, name="times") for v in times]
    n = len(t)
    if n < 2 or len(values) != n or len(covariance) != n:
        raise ValueError("times, values and covariance must have the same length >= 2")
    if any(t[i + 1] <= t[i] for i in range(n - 1)):
        raise ValueError("times must be strictly increasing")
    vs = require_finite_real(shared_variance, name="shared_variance")
    rows: list[tuple[float, ...]] = []
    for tau in new_times:
        x = require_finite_real(tau, name="new_times")
        if x < t[0] or x > t[-1]:
            raise ValueError(f"time {x} is outside the samples; no extrapolation")
        j = max(i for i in range(n - 1) if t[i] <= x) if x < t[-1] else n - 2
        gap = t[j + 1] - t[j]
        if max_gap is not None and gap > max_gap:
            raise ValueError(f"time {x} falls in a gap of {gap} > max_gap")
        w = (x - t[j]) / gap
        row = [0.0] * n
        row[j] = 1.0 - w
        row[j + 1] = w
        rows.append(tuple(row))
    m = len(rows)
    out_values = tuple(
        math.fsum(rows[a][i] * values[i] for i in range(n)) for a in range(m)
    )
    cov = tuple(
        tuple(
            math.fsum(
                rows[a][i] * covariance[i][k] * rows[b][k]
                for i in range(n)
                for k in range(n)
            )
            + vs
            for b in range(m)
        )
        for a in range(m)
    )
    return InterpolatedSeries(
        tuple(float(v) for v in new_times), out_values, cov, tuple(rows), vs
    )


@dataclass(frozen=True)
class ClockAlignment:
    """Offset and drift of a clock against a reference.

    The model is ``reference - local = offset + drift * local``.

    Attributes:
        offset: Offset at local time zero.
        drift: Rate difference (dimensionless).
        covariance: Covariance of ``(offset, drift)``.
        correlation: Correlation of the two estimates; zero only when the
            local times are centred.
        n_anchors: Number of synchronization anchors.

    References:
        [EQ-MEAS-QC-002]. No mathematical equation is evaluated.

    """

    offset: float
    drift: float
    covariance: tuple[tuple[float, float], tuple[float, float]]
    correlation: float
    n_anchors: int

    @_equation("EQ-MEAS-QC-002")
    def align(self, local_time: float) -> tuple[float, float]:
        """Return the reference time of a local time and its uncertainty.

        Args:
            local_time: Time on the local clock.

        Returns:
            ``(reference_time, standard_uncertainty)``; the uncertainty uses
            the covariance of offset and drift.

        References:
            [EQ-MEAS-QC-002].

        """
        t = require_finite_real(local_time, name="local_time")
        (v_a, c), (_, v_b) = self.covariance
        var = v_a + 2.0 * t * c + t * t * v_b
        return t + self.offset + self.drift * t, math.sqrt(max(var, 0.0))


@_equation("EQ-MEAS-QC-002")
@_scientific_method(
    "uncertis.fit_clock", operation="measurement.quality.clock_offset_drift_fit"
)
def fit_clock(
    local_times: Sequence[float],
    reference_times: Sequence[float],
    timing_sd: float,
) -> ClockAlignment:
    """Fit clock offset and drift by least squares with known timing noise.

    Args:
        local_times: Anchor times on the local clock.
        reference_times: The same anchors on the reference clock.
        timing_sd: Standard deviation of the anchor timing noise.

    Returns:
        The alignment with its covariance.

    References:
        [EQ-MEAS-QC-002].

    """
    x = [require_finite_real(v, name="local_times") for v in local_times]
    n = len(x)
    if n < 3 or len(reference_times) != n:
        raise ValueError("at least three paired anchors are required")
    sigma = require_finite_real(timing_sd, name="timing_sd")
    if sigma <= 0.0:
        raise ValueError("timing_sd must be positive")
    d = [
        require_finite_real(r, name="reference_times") - xi
        for r, xi in zip(reference_times, x, strict=True)
    ]
    xm = math.fsum(x) / n
    dm = math.fsum(d) / n
    sxx = math.fsum((v - xm) ** 2 for v in x)
    if sxx == 0.0:
        raise ValueError("anchors must not all be at the same time")
    drift = math.fsum((x[i] - xm) * (d[i] - dm) for i in range(n)) / sxx
    offset = dm - drift * xm
    var_b = sigma**2 / sxx
    var_a = sigma**2 * (1.0 / n + xm**2 / sxx)
    cov_ab = -xm * sigma**2 / sxx
    corr = cov_ab / math.sqrt(var_a * var_b)
    return ClockAlignment(offset, drift, ((var_a, cov_ab), (cov_ab, var_b)), corr, n)


@_equation("EQ-MEAS-QC-003")
def _low_median(values: Sequence[float]) -> float:
    """Return the low median, the ``((n + 1) // 2)``-th order statistic.

    References:
        [EQ-MEAS-QC-003]. No mathematical equation is evaluated.

    """
    s = sorted(values)
    return s[(len(s) + 1) // 2 - 1]


@_equation("EQ-MEAS-QC-003")
def _high_median(values: Sequence[float]) -> float:
    """Return the high median, the ``(n // 2 + 1)``-th order statistic.

    References:
        [EQ-MEAS-QC-003]. No mathematical equation is evaluated.

    """
    s = sorted(values)
    return s[len(s) // 2]


@dataclass(frozen=True)
class RobustScale:
    """Three robust scale estimates of one sample.

    Attributes:
        mad: ``1.4826 med |x - med x|``.
        qn: ``2.2219`` times the ``C(h, 2)``-th smallest pairwise distance,
            ``h = n // 2 + 1``.
        sn: ``1.1926 lomed_i himed_j |x_i - x_j|``.
        degenerate: ``True`` when all three are zero (more than half of the
            values are identical); no scale-based rule can then be applied.
        message: Plain statement of the result.

    References:
        [EQ-MEAS-QC-003]. No mathematical equation is evaluated.

    """

    mad: float
    qn: float
    sn: float
    degenerate: bool
    message: str


@_equation("EQ-MEAS-QC-003")
@_scientific_method(
    "uncertis.robust_scale", operation="measurement.quality.robust_scale_estimates"
)
def robust_scale(values: Sequence[float]) -> RobustScale:
    """Return the scaled MAD, Qn and Sn of a sample.

    The constants make each estimator consistent for the standard deviation
    of a normal law; no small-sample correction factor is applied.

    Args:
        values: Sample, at least two values.

    Returns:
        The three estimates and a degeneracy flag.

    References:
        [EQ-MEAS-QC-003].

    """
    x = [require_finite_real(v, name="values") for v in values]
    n = len(x)
    if n < 2:
        raise ValueError("at least two values are required")
    med = median(x)
    mad = _MAD_CONSTANT * median([abs(v - med) for v in x])
    h = n // 2 + 1
    k = h * (h - 1) // 2
    pairs = sorted(abs(x[i] - x[j]) for i in range(n) for j in range(i + 1, n))
    qn = _QN_CONSTANT * pairs[k - 1]
    sn = _SN_CONSTANT * _low_median(
        [_high_median([abs(xi - xj) for xj in x]) for xi in x]
    )
    degenerate = mad == 0.0 and qn == 0.0 and sn == 0.0
    if degenerate:
        message = (
            "all robust scales are zero: more than half of the values are "
            "identical; no scale-based outlier rule applies"
        )
    elif mad == 0.0:
        message = "the MAD is zero; use Qn or Sn"
    else:
        message = "all robust scales are positive"
    return RobustScale(mad, qn, sn, degenerate, message)


@dataclass(frozen=True)
class HuberLocation:
    """Huber M-estimate of location with a fixed scale.

    Attributes:
        estimate: Location estimate.
        standard_error: ``s sqrt(mean psi^2) / mean psi' / sqrt(n)``.
        scale: Scale used (scaled MAD unless given).
        k: Tuning constant, in units of the scale.
        weights: Final weights ``psi(r) / r``; one for unaffected records.
        iterations: Iterations from the median.
        n: Sample size; no record is removed.

    References:
        [EQ-MEAS-QC-004]. No mathematical equation is evaluated.

    """

    estimate: float
    standard_error: float
    scale: float
    k: float
    weights: tuple[float, ...]
    iterations: int
    n: int


@_equation("EQ-MEAS-QC-004")
@_source("REF-HUBER-1964", where=None, relation="background")
@_scientific_method(
    "uncertis.huber_location", operation="measurement.data.robust_location"
)
def huber_location(
    values: Sequence[float],
    *,
    k: float = 1.5,
    scale: float | None = None,
    tolerance: float = 1e-14,
    max_iterations: int = 500,
) -> HuberLocation:
    """Return the Huber M-estimate of location, iterated from the median.

    The median, the scale and the iteration are formed from the values minus
    one of the values (the low median), so that the weights, the scale, the
    standard error and the number of iterations do not depend on the origin
    of the values; only the estimate carries it.

    Args:
        values: Sample.
        k: Tuning constant; 1.5 is a common choice, not a property of the
            data, and is reported with the result.
        scale: Fixed scale; the scaled MAD by default.
        tolerance: Convergence threshold, relative to the scale.
        max_iterations: Iteration budget.

    Returns:
        The estimate, its asymptotic standard error and the weights.

    Raises:
        ValueError: If the scale is zero (see ``robust_scale``) or the values
            are further apart than the largest float.

    References:
        [EQ-MEAS-QC-004], [REF-HUBER-1964].

    """
    known_number(tolerance, "tolerance")
    integer_at_least(max_iterations, "max_iterations", 0)
    x = [require_finite_real(v, name="values") for v in values]
    n = len(x)
    if n < 2:
        raise ValueError("at least two values are required")
    c = require_finite_real(k, name="k")
    if c <= 0.0:
        raise ValueError("k must be positive")
    reference = _low_median(x)
    dev = [v - reference for v in x]
    if not all(math.isfinite(d) for d in dev):
        raise ValueError("the values are further apart than the largest float")
    med = median(dev)
    s = (
        _MAD_CONSTANT * median([abs(d - med) for d in dev])
        if scale is None
        else require_finite_real(scale, name="scale")
    )
    if s <= 0.0:
        raise ValueError(
            "the scale is zero; more than half of the values may be identical"
        )

    def weight(r: float) -> float:
        """Return the Huber weight ``psi(r) / r``.

        References:
            [EQ-MEAS-QC-004].

        """
        return 1.0 if abs(r) <= c else c / abs(r)

    mu = med
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        w = [weight((d - mu) / s) for d in dev]
        new = math.fsum(wi * d for wi, d in zip(w, dev, strict=True)) / math.fsum(w)
        converged = abs(new - mu) <= tolerance * s
        mu = new
        if converged:
            break
    r = [(d - mu) / s for d in dev]
    psi = [max(-c, min(c, ri)) for ri in r]
    dpsi = [1.0 if abs(ri) <= c else 0.0 for ri in r]
    mean_dpsi = math.fsum(dpsi) / n
    se = (
        s * math.sqrt(math.fsum(p * p for p in psi) / n) / mean_dpsi / math.sqrt(n)
        if mean_dpsi > 0.0
        else math.inf
    )
    mu += reference
    return HuberLocation(mu, se, s, c, tuple(weight(ri) for ri in r), iterations, n)


@dataclass(frozen=True)
class PairwiseCorrelation:
    """Pairwise-complete Pearson correlations.

    Attributes:
        matrix: Correlation of each pair over the rows where both are
            present.
        counts: Number of complete rows for each pair.

    References:
        [EQ-MEAS-QC-005]. No mathematical equation is evaluated.

    """

    matrix: Matrix
    counts: tuple[tuple[int, ...], ...]


@_equation("EQ-MEAS-QC-005")
@_scientific_method(
    "uncertis.pairwise_correlation",
    operation="measurement.quality.pairwise_complete_correlation",
)
def pairwise_correlation(rows: Sequence[Sequence[float | None]]) -> PairwiseCorrelation:
    """Return pairwise-complete correlations; ``None`` marks a missing value.

    Args:
        rows: Observations, one sequence per row.

    Returns:
        The correlation matrix and the pair counts. The matrix need not be
        positive semidefinite; check it with :func:`check_covariance`. An
        entry is ``nan`` when fewer than two rows are complete for the pair
        or one of the two columns is constant over them; a value does not
        depend on the scale or the origin of either column.

    References:
        [EQ-MEAS-QC-005].

    """
    if not rows:
        raise ValueError("rows must not be empty")
    p = len(rows[0])
    if any(len(r) != p for r in rows):
        raise ValueError("rows must have the same length")
    mat = [[1.0] * p for _ in range(p)]
    counts = [[0] * p for _ in range(p)]
    for a in range(p):
        for b in range(p):
            pairs = [
                (float(r[a]), float(r[b]))  # type: ignore[arg-type]
                for r in rows
                if r[a] is not None and r[b] is not None
            ]
            counts[a][b] = len(pairs)
            if a == b:
                continue
            if len(pairs) < 2:
                mat[a][b] = math.nan
                continue
            value = _correlation([u for u, _ in pairs], [v for _, v in pairs])
            mat[a][b] = math.nan if value is None else value
    return PairwiseCorrelation(
        tuple(tuple(r) for r in mat), tuple(tuple(r) for r in counts)
    )


@dataclass(frozen=True)
class CovarianceCheck:
    """Whether a symmetric matrix can serve as a covariance.

    Attributes:
        eigenvalues: Eigenvalues in ascending order.
        min_eigenvalue: The smallest eigenvalue.
        positive_semidefinite: ``min_eigenvalue >= -tolerance * max |lambda|``.
        message: Plain statement; a failed check needs an explicit,
            recorded remediation before the matrix is used.

    References:
        [EQ-MEAS-QC-005]. No mathematical equation is evaluated.

    """

    eigenvalues: tuple[float, ...]
    min_eigenvalue: float
    positive_semidefinite: bool
    message: str


@_equation("EQ-MEAS-QC-005")
@_scientific_method(
    "uncertis.check_covariance",
    operation="measurement.quality.covariance_validity_check",
)
def check_covariance(
    matrix: Sequence[Sequence[float]], *, tolerance: float = 1e-12
) -> CovarianceCheck:
    """Check that a matrix is symmetric and positive semidefinite.

    Args:
        matrix: Square matrix.
        tolerance: Relative tolerance for negative rounding eigenvalues.

    Returns:
        The eigenvalues and the verdict.

    Raises:
        ValueError: If the matrix is not square, finite and symmetric.

    References:
        [EQ-MEAS-QC-005].

    """
    known_number(tolerance, "tolerance")
    n = len(matrix)
    if n == 0 or any(len(r) != n for r in matrix):
        raise ValueError("matrix must be square")
    m = tuple(tuple(require_finite_real(v, name="matrix") for v in r) for r in matrix)
    scale = max(abs(v) for r in m for v in r) or 1.0
    if any(abs(m[i][j] - m[j][i]) > 1e-12 * scale for i in range(n) for j in range(n)):
        raise ValueError("matrix must be symmetric")
    eig, _ = symmetric_eigen(m)
    lam = tuple(float(v) for v in eig)
    top = max(abs(v) for v in lam) or 1.0
    ok = lam[0] >= -tolerance * top
    message = (
        "positive semidefinite"
        if ok
        else f"not positive semidefinite (min eigenvalue {lam[0]:.6g}); "
        "do not use as a covariance without a recorded remediation"
    )
    return CovarianceCheck(lam, lam[0], ok, message)


@dataclass(frozen=True)
class QualityPolicy:
    """Versioned thresholds of the quality checks.

    Attributes:
        version: Identifier stored with every flag.
        valid_range: Physically plausible interval, or ``None``.
        calibrated_range: Calibrated interval, or ``None``.
        clip_limits: Lowest and highest representable indication, or
            ``None``.
        stuck_run: Number of identical consecutive values that counts as a
            stuck sensor, or ``None``.
        spike_threshold: Multiple of the robust scale (Qn) by which a value
            must differ from the median of its neighbours to be flagged, or
            ``None``.
        spike_window: Neighbours on each side for the spike check.

    References:
        [EQ-MEAS-QC-003]. No mathematical equation is evaluated.

    """

    version: str
    valid_range: tuple[float, float] | None = None
    calibrated_range: tuple[float, float] | None = None
    clip_limits: tuple[float, float] | None = None
    stuck_run: int | None = None
    spike_threshold: float | None = None
    spike_window: int = 3


@dataclass(frozen=True)
class QualityFlag:
    """Evidence attached to one record; the record itself is kept.

    Attributes:
        index: Position of the record.
        check: Name of the check.
        severity: ``"info"``, ``"warning"`` or ``"error"``.
        evidence: What was observed.
        policy_version: Version of the policy that raised the flag.

    References:
        [EQ-MEAS-QC-003]. No mathematical equation is evaluated.

    """

    index: int
    check: str
    severity: str
    evidence: str
    policy_version: str


@_equation("EQ-MEAS-QC-003")
@_scientific_method(
    "uncertis.quality_flags", operation="measurement.quality.series_flagging"
)
def quality_flags(
    values: Sequence[float | None], policy: QualityPolicy
) -> tuple[QualityFlag, ...]:
    """Return the quality flags of a series under a policy.

    Checks: missing or nonfinite values, values at the clip limits (sensor
    clipping, distinguished from a physical exceedance beyond the valid
    range), values outside the valid or calibrated range, stuck runs and
    spikes. No value is removed or changed.

    Args:
        values: Series; ``None`` marks a missing value.
        policy: Versioned thresholds.

    Returns:
        Flags ordered by index and check.

    References:
        [EQ-MEAS-QC-003].

    """
    flags: list[QualityFlag] = []
    ver = policy.version

    def add(i: int, check: str, severity: str, evidence: str) -> None:
        """Append a flag.

        References:
            [EQ-MEAS-QC-003]. No mathematical equation is evaluated.

        """
        flags.append(QualityFlag(i, check, severity, evidence, ver))

    present: list[tuple[int, float]] = []
    for i, v in enumerate(values):
        if v is None or not math.isfinite(v):
            add(i, "missing", "warning", "missing or nonfinite value")
            continue
        present.append((i, float(v)))
        if policy.clip_limits is not None and (
            v <= policy.clip_limits[0] or v >= policy.clip_limits[1]
        ):
            add(i, "clipped", "warning", f"{v} at a clip limit {policy.clip_limits}")
        elif policy.valid_range is not None and not (
            policy.valid_range[0] <= v <= policy.valid_range[1]
        ):
            add(i, "implausible", "error", f"{v} outside {policy.valid_range}")
        if policy.calibrated_range is not None and not (
            policy.calibrated_range[0] <= v <= policy.calibrated_range[1]
        ):
            add(i, "uncalibrated", "warning", f"{v} outside {policy.calibrated_range}")
    if policy.stuck_run is not None and policy.stuck_run >= 2:
        start = 0
        for j in range(1, len(present) + 1):
            if j == len(present) or present[j][1] != present[start][1]:
                if j - start >= policy.stuck_run:
                    for idx, _ in present[start:j]:
                        add(idx, "stuck", "warning", f"{j - start} identical values")
                start = j
    if policy.spike_threshold is not None and len(present) >= 3:
        scale = robust_scale([v for _, v in present])
        if not scale.degenerate and scale.qn > 0.0:
            w = policy.spike_window
            for pos, (idx, v) in enumerate(present):
                nbrs = [
                    present[q][1]
                    for q in range(max(0, pos - w), min(len(present), pos + w + 1))
                    if q != pos
                ]
                dev = abs(v - median(nbrs))
                if dev > policy.spike_threshold * scale.qn:
                    add(
                        idx,
                        "spike",
                        "warning",
                        f"{dev:.6g} from the neighbour median, {dev / scale.qn:.3g} Qn",
                    )
    flags.sort(key=lambda f: (f.index, f.check))
    return tuple(flags)


@_equation("EQ-MEAS-QC-006")
@_scientific_method(
    "uncertis.content_digest", operation="measurement.data.content_fingerprint"
)
def content_digest(data: bytes | str) -> str:
    """Return the SHA-256 digest of raw content.

    Args:
        data: Bytes, or text encoded as UTF-8.

    Returns:
        ``"sha256:<hex>"``.

    References:
        [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

    """
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ProcessingStep:
    """One step of a processing lineage.

    Attributes:
        step_id: Unique identifier.
        transform: Registered transformation identifier (no code is stored
            or executed).
        inputs: Digests of the input data.
        outputs: Digests of the output data.
        config: JSON-serializable configuration.
        code_version: Version of the code that ran the step.
        parents: Identifiers of the steps whose outputs this step consumes.
        seed: Random seed, if any.

    References:
        [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

    """

    step_id: str
    transform: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    config: Mapping[str, Any] = field(default_factory=dict)
    code_version: str = ""
    parents: tuple[str, ...] = ()
    seed: int | None = None

    @_equation("EQ-MEAS-QC-006")
    def as_dict(self) -> dict[str, Any]:
        """Return the step as plain JSON data.

        References:
            [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

        """
        return {
            "step_id": self.step_id,
            "transform": self.transform,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "config": dict(self.config),
            "code_version": self.code_version,
            "parents": list(self.parents),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class Lineage:
    """Directed acyclic graph of processing steps.

    Attributes:
        steps: Steps in insertion order; every parent precedes its children.

    References:
        [EQ-MEAS-QC-006].

    """

    steps: tuple[ProcessingStep, ...] = ()

    @_equation("EQ-MEAS-QC-006")
    def add(self, step: ProcessingStep) -> Lineage:
        """Return a new lineage with ``step`` appended.

        Args:
            step: The step; its parents must already be present.

        Returns:
            The extended lineage (the original is unchanged).

        Raises:
            ValueError: If the identifier repeats, a parent is unknown, or
                the step is its own parent.

        References:
            [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

        """
        known = {s.step_id for s in self.steps}
        if step.step_id in known:
            raise ValueError(f"duplicate step id {step.step_id!r}")
        if step.step_id in step.parents:
            raise ValueError("a step cannot be its own parent")
        missing = [p for p in step.parents if p not in known]
        if missing:
            raise ValueError(f"unknown parent step(s): {missing}")
        json.dumps(dict(step.config), sort_keys=True, allow_nan=False)
        return Lineage((*self.steps, step))

    @_equation("EQ-MEAS-QC-006")
    def canonical_json(self) -> str:
        """Return the deterministic JSON form with the schema version.

        References:
            [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

        """
        doc = {
            "schema_version": LINEAGE_SCHEMA_VERSION,
            "steps": sorted(
                (s.as_dict() for s in self.steps), key=lambda d: d["step_id"]
            ),
        }
        return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @_equation("EQ-MEAS-QC-006")
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

        """
        return content_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-QC-006")
    def from_json(cls, text: str) -> Lineage:
        """Rebuild a lineage from canonical JSON, checking the graph.

        Args:
            text: JSON produced by :meth:`canonical_json`.

        Returns:
            The lineage, steps ordered so that parents come first.

        Raises:
            ValueError: If the schema version is unknown or the graph has a
                cycle or an unknown parent.

        References:
            [EQ-MEAS-QC-006]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        version = doc.get("schema_version")
        if version != LINEAGE_SCHEMA_VERSION:
            raise ValueError(
                f"unknown lineage schema version {version!r}; no migration is defined"
            )
        pending = {
            d["step_id"]: ProcessingStep(
                d["step_id"],
                d["transform"],
                tuple(d["inputs"]),
                tuple(d["outputs"]),
                d["config"],
                d["code_version"],
                tuple(d["parents"]),
                d["seed"],
            )
            for d in doc["steps"]
        }
        lineage = cls()
        while pending:
            ready = sorted(
                sid
                for sid, s in pending.items()
                if all(p in {x.step_id for x in lineage.steps} for p in s.parents)
            )
            if not ready:
                raise ValueError(
                    "the lineage has a cycle or an unknown parent among "
                    f"{sorted(pending)}"
                )
            for sid in ready:
                lineage = lineage.add(pending.pop(sid))
        return lineage
