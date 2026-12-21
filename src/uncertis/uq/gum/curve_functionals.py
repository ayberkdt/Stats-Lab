"""Integrated quantities and the peak of a sampled curve.

A curve measured at the points ``t_1 < .. < t_m`` comes with a full sample
covariance ``S`` (EQ-MEAS-GUM-023 describes where it comes from). Two derived
measurands are asked for most often:

* an **integral** computed by the trapezoid or Simpson rule is a linear
  functional ``w^T y`` of the samples, so the law of propagation of
  uncertainty is exact for the rule: ``var = w^T S w``, the covariance of two
  such functionals is ``w_1^T S w_2`` and the covariance of a functional with
  the samples is ``S w`` [EQ-MEAS-GUM-027];
* the **peak** (time and value of the maximum) from the sample maximum and the
  three-point parabola through the maximum and its two neighbours. The vertex
  is a nonlinear function of three samples; its first-order sensitivities are
  derived here and the covariance of time and value is ``G S_3 G^T``. The
  interpolation is refused, with the reason, for a tie of the maximum, a peak
  at the boundary or a triplet that is not concave [EQ-MEAS-GUM-028].

A seeded Monte Carlo check re-selects the maximum in every draw, so it also
measures how often the selected sample changes, which the first-order result
cannot see; a coverage study on a known curve compares the stated intervals
with the truth [EQ-MEAS-GUM-029].

The first-order peak uncertainty is conditional on the selected sample index.
No Monte Carlo draw is dropped: draws for which the interpolation is refused
are counted and reported.

References:
    [EQ-MEAS-GUM-027], [EQ-MEAS-GUM-028], [EQ-MEAS-GUM-029],
    [REF-JCGM-100-2008], [REF-JCGM-102-2011], [REF-JCGM-101-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real
from uncertis.numerics.linalg import cholesky_semidefinite
from uncertis.uq.gum.monte_carlo import draw_multivariate_normal

__all__ = [
    "CurveFunctionalCoverage",
    "IntegratedQuantity",
    "PeakEstimate",
    "PeakMonteCarlo",
    "functional_cross_covariance",
    "functional_sample_covariance",
    "integral_coverage_study",
    "integral_of_curve",
    "peak_functional_covariance",
    "peak_coverage_study",
    "peak_monte_carlo",
    "peak_of_curve",
    "simpson_weights",
    "trapezoid_weights",
]

_NORMAL = NormalDist()
_SPACING_RTOL = 1e-9


@dataclass(frozen=True)
class IntegratedQuantity:
    """An integral of a sampled curve as a linear functional ``w^T y``.

    Attributes:
        rule: ``"trapezoid"`` or ``"simpson"``.
        weights: Quadrature weights ``w``.
        value: ``w^T y``.
        variance: ``w^T S w`` or ``None`` without a covariance.
        standard_uncertainty: Square root of the variance or ``None``.

    References:
        [EQ-MEAS-GUM-027]. No mathematical equation is evaluated.

    """

    rule: str
    weights: tuple[float, ...]
    value: float
    variance: float | None
    standard_uncertainty: float | None


@dataclass(frozen=True)
class PeakEstimate:
    """Peak of a sampled curve from the sample maximum and a parabola.

    Attributes:
        index: Index ``k`` of the selected maximum sample (first of a tie).
        grid_time: ``t_k``.
        sample_max: ``y_k``.
        tie_indices: All indices that equal the maximum within the tie
            tolerance (``(k,)`` when unique).
        flags: Subset of ``"tie"``, ``"boundary"``, ``"non_concave"``.
        interpolated: Whether the parabolic vertex was computed.
        reason: Why the interpolation was refused, else ``None``.
        time: Vertex time if interpolated, else ``t_k``.
        value: Vertex value if interpolated, else ``y_k``.
        time_uncertainty: First-order ``u(t*)``; ``None`` if refused or no
            covariance.
        value_uncertainty: First-order ``u(p*)`` of the vertex value (the
            interpolated one) or of ``y_k`` when refused; ``None`` without a
            covariance.
        covariance: 2x2 covariance of ``(t*, p*)`` or ``None``.
        sensitivities: Rows ``(d t*, d p*)`` with respect to
            ``(y_{k-1}, y_k, y_{k+1})`` or ``None``.

    References:
        [EQ-MEAS-GUM-028]. No mathematical equation is evaluated.

    """

    index: int
    grid_time: float
    sample_max: float
    tie_indices: tuple[int, ...]
    flags: tuple[str, ...]
    interpolated: bool
    reason: str | None
    time: float
    value: float
    time_uncertainty: float | None
    value_uncertainty: float | None
    covariance: tuple[tuple[float, float], tuple[float, float]] | None
    sensitivities: tuple[tuple[float, float, float], tuple[float, float, float]] | None


@dataclass(frozen=True)
class PeakMonteCarlo:
    """Monte Carlo summary of the peak with re-selection of the maximum.

    Attributes:
        draws: Number of curves drawn.
        n_interpolated: Draws with a valid parabolic vertex.
        n_refused: Draws where the interpolation was refused
            (``draws - n_interpolated``); none is dropped from ``draws``.
        index_changed_fraction: Share of draws whose maximum index differs
            from the index of the estimate.
        time_mean: Mean vertex time over interpolated draws.
        time_sd: Standard deviation of the vertex time.
        value_mean: Mean vertex value.
        value_sd: Standard deviation of the vertex value.
        time_mcse: ``time_sd / sqrt(n_interpolated)``.
        value_mcse: ``value_sd / sqrt(n_interpolated)``.
        sample_max_mean: Mean of the sample maximum over all draws.
        sample_max_sd: Standard deviation of the sample maximum.

    References:
        [EQ-MEAS-GUM-029]. No mathematical equation is evaluated.

    """

    draws: int
    n_interpolated: int
    n_refused: int
    index_changed_fraction: float
    time_mean: float
    time_sd: float
    value_mean: float
    value_sd: float
    time_mcse: float
    value_mcse: float
    sample_max_mean: float
    sample_max_sd: float


@dataclass(frozen=True)
class CurveFunctionalCoverage:
    """Coverage of a stated interval over repeated seeded records.

    Attributes:
        quantity: What was covered (``"integral"``, ``"peak_time"``,
            ``"peak_value"``).
        level: Nominal level.
        replications: Number of simulated records.
        evaluated: Records with a stated interval (a refused interpolation
            gives none).
        coverage: Fraction of evaluated intervals that hold the truth.
        mcse: Binomial standard error of ``coverage``.
        z: ``(coverage - level) / mcse`` (``0`` if ``mcse`` is zero).
        truth: The known value.

    References:
        [EQ-MEAS-GUM-029]. No mathematical equation is evaluated.

    """

    quantity: str
    level: float
    replications: int
    evaluated: int
    coverage: float
    mcse: float
    z: float
    truth: float


@_equation("EQ-MEAS-GUM-027")
def _values(y: Sequence[float], name: str, minimum: int) -> tuple[float, ...]:
    """Validate a sequence of finite reals.

    Args:
        y: Values.
        name: Argument name for messages.
        minimum: Smallest length allowed.

    Returns:
        The values as a tuple of floats.

    Raises:
        ValueError: If too short or not finite.

    References:
        [EQ-MEAS-GUM-027]. No mathematical equation is evaluated.

    """
    out = tuple(require_finite_real(v, name=name) for v in y)
    if len(out) < minimum:
        raise ValueError(f"{name} needs at least {minimum} points")
    return out


@_equation("EQ-MEAS-GUM-027")
def _grid(grid: Sequence[float], minimum: int = 2) -> tuple[float, ...]:
    """Validate a strictly increasing grid.

    Args:
        grid: Grid points.
        minimum: Smallest number of points.

    Returns:
        The grid as a tuple.

    Raises:
        ValueError: If not finite, too short or not strictly increasing.

    References:
        [EQ-MEAS-GUM-027]. No mathematical equation is evaluated.

    """
    t = _values(grid, "grid", minimum)
    if any(b <= a for a, b in zip(t, t[1:], strict=False)):
        raise ValueError("grid must be strictly increasing")
    return t


@_source(
    "REF-JCGM-102-2011",
    where="Section 3.20",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
def _covariance(
    covariance: Sequence[Sequence[float]], m: int
) -> tuple[tuple[float, ...], ...]:
    """Validate a symmetric positive-semidefinite ``m x m`` covariance.

    Args:
        covariance: Candidate matrix.
        m: Required size.

    Returns:
        The matrix as nested tuples of floats.

    Raises:
        ValueError: If the shape, symmetry or definiteness is wrong.

    References:
        [REF-JCGM-102-2011, Section 3.20]. No mathematical equation is evaluated.

    """
    mat = tuple(
        tuple(require_finite_real(v, name="covariance") for v in row)
        for row in covariance
    )
    if len(mat) != m or any(len(row) != m for row in mat):
        raise ValueError(f"covariance must be {m} x {m}")
    scale = max((abs(v) for row in mat for v in row), default=0.0)
    for i in range(m):
        for j in range(i):
            if abs(mat[i][j] - mat[j][i]) > 1e-9 * max(scale, 1e-300):
                raise ValueError("covariance must be symmetric")
    cholesky_semidefinite(mat)
    return mat


@_equation("EQ-MEAS-GUM-027")
@_scientific_method(
    "uncertis.trapezoid_weights", operation="uq.quadrature.integral_weights"
)
def trapezoid_weights(grid: Sequence[float]) -> tuple[float, ...]:
    """Return the weights of the composite trapezoid rule.

    Args:
        grid: Strictly increasing points (not necessarily equally spaced),
            at least two.

    Returns:
        ``w`` with ``w_j = (t_{j+1} - t_{j-1}) / 2`` inside and half a step at
        the ends, so that ``w^T y`` approximates ``int y dt``.

    Raises:
        ValueError: If the grid is invalid.

    Equation:
        [EQ-MEAS-GUM-027].

    References:
        [EQ-MEAS-GUM-027]; the weights are the textbook trapezoid rule,
        written here as a linear functional.

    """
    t = _grid(grid)
    m = len(t)
    w = [0.0] * m
    for j in range(m - 1):
        h = t[j + 1] - t[j]
        w[j] += h / 2.0
        w[j + 1] += h / 2.0
    return tuple(w)


@_equation("EQ-MEAS-GUM-027")
@_scientific_method(
    "uncertis.simpson_weights", operation="uq.quadrature.integral_weights"
)
def simpson_weights(grid: Sequence[float]) -> tuple[float, ...]:
    """Return the weights of the composite Simpson rule.

    Args:
        grid: Equally spaced points (relative tolerance 1e-9) with an odd
            number of points, at least three (an even number of intervals).

    Returns:
        ``w = (h/3)(1, 4, 2, 4, .., 2, 4, 1)``.

    Raises:
        ValueError: If the grid is not equally spaced or has an even number
            of points (Simpson needs an even number of intervals; use the
            trapezoid rule or drop a point).

    Equation:
        [EQ-MEAS-GUM-027].

    References:
        [EQ-MEAS-GUM-027]; the weights are the textbook composite Simpson
        rule, written here as a linear functional.

    """
    t = _grid(grid, 3)
    m = len(t)
    if m % 2 == 0:
        raise ValueError(
            "Simpson's rule needs an odd number of points (an even number of "
            f"intervals), got {m}"
        )
    h = (t[-1] - t[0]) / (m - 1)
    if any(
        abs((b - a) - h) > _SPACING_RTOL * h for a, b in zip(t, t[1:], strict=False)
    ):
        raise ValueError("Simpson's rule needs equally spaced points")
    w = [4.0 if j % 2 else 2.0 for j in range(m)]
    w[0] = w[-1] = 1.0
    return tuple(h / 3.0 * v for v in w)


@_equation("EQ-MEAS-GUM-027")
def _quad_form(
    u: Sequence[float], mat: Sequence[Sequence[float]], v: Sequence[float]
) -> float:
    """Return ``u^T M v`` with compensated summation.

    Args:
        u: Left vector.
        mat: Square matrix.
        v: Right vector.

    Returns:
        The bilinear form.

    References:
        [EQ-MEAS-GUM-027]. The bilinear form ``u^T M v`` is evaluated.

    """
    return math.fsum(
        u[i] * mat[i][j] * v[j]
        for i in range(len(u))
        for j in range(len(v))
        if u[i] != 0.0 and v[j] != 0.0
    )


@_equation("EQ-MEAS-GUM-027")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "A weighted linear curve integral has the exact variance obtained from "
        "the correlated-input covariance law."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Section 6.3.1.3, Eq. (8)",
    review="equation_read",
    relation="background",
    note=(
        "Propagation of a linear functional uses the published matrix "
        "covariance law with a row of quadrature weights."
    ),
)
@_scientific_method(
    "uncertis.integral_of_curve", operation="uq.functional.curve_integral"
)
def integral_of_curve(
    grid: Sequence[float],
    y: Sequence[float],
    covariance: Sequence[Sequence[float]] | None = None,
    *,
    rule: str = "trapezoid",
) -> IntegratedQuantity:
    """Integrate a sampled curve and propagate its sample covariance.

    Args:
        grid: Sample points.
        y: Sample values.
        covariance: Full ``m x m`` covariance of ``y`` (positive
            semidefinite) or ``None``.
        rule: ``"trapezoid"`` or ``"simpson"``.

    Returns:
        The integral with ``w^T S w`` and its square root.

    Raises:
        ValueError: If the rule is unknown or an input is invalid.

    Equation:
        [EQ-MEAS-GUM-027].

    References:
        [REF-JCGM-100-2008, Section 5.2.2], [REF-JCGM-102-2011].

    """
    t = _grid(grid)
    values = _values(y, "y", 2)
    if len(values) != len(t):
        raise ValueError("y must match the grid")
    if rule == "trapezoid":
        w = trapezoid_weights(t)
    elif rule == "simpson":
        w = simpson_weights(t)
    else:
        raise ValueError("rule must be 'trapezoid' or 'simpson'")
    value = math.fsum(a * b for a, b in zip(w, values, strict=True))
    if covariance is None:
        return IntegratedQuantity(rule, w, value, None, None)
    s = _covariance(covariance, len(t))
    var = _quad_form(w, s, w)
    return IntegratedQuantity(rule, w, value, var, math.sqrt(max(var, 0.0)))


@_equation("EQ-MEAS-GUM-027")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "The bilinear covariance is the cross term obtained from the guide's "
        "scalar covariance law."
    ),
)
@_scientific_method(
    "uncertis.functional_cross_covariance", operation="uq.functional.linear_covariance"
)
def functional_cross_covariance(
    weights_1: Sequence[float],
    weights_2: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> float:
    """Return the covariance ``w_1^T S w_2`` of two linear functionals.

    Args:
        weights_1: Weights of the first functional.
        weights_2: Weights of the second functional.
        covariance: Sample covariance ``S``.

    Returns:
        ``w_1^T S w_2``; with ``w_1 = w_2`` it is the variance.

    Raises:
        ValueError: If the sizes disagree.

    Equation:
        [EQ-MEAS-GUM-027].

    References:
        [REF-JCGM-100-2008, Section 5.2.2].

    """
    w1 = _values(weights_1, "weights_1", 1)
    w2 = _values(weights_2, "weights_2", 1)
    if len(w1) != len(w2):
        raise ValueError("the two weight vectors must have the same length")
    s = _covariance(covariance, len(w1))
    return _quad_form(w1, s, w2)


@_equation("EQ-MEAS-GUM-027")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.2.2, Eq. (16)",
    review="equation_read",
    relation="background",
    note=(
        "Taking a sample coordinate as one functional gives the corresponding "
        "covariance-column expression."
    ),
)
@_scientific_method(
    "uncertis.functional_sample_covariance", operation="uq.functional.linear_covariance"
)
def functional_sample_covariance(
    weights: Sequence[float], covariance: Sequence[Sequence[float]]
) -> tuple[float, ...]:
    """Return the covariance of a functional with every sample, ``S w``.

    Args:
        weights: Weights ``w`` of the functional.
        covariance: Sample covariance ``S``.

    Returns:
        ``(cov(w^T y, y_j))_j = (S w)_j``.

    Raises:
        ValueError: If the sizes disagree.

    Equation:
        [EQ-MEAS-GUM-027].

    References:
        [REF-JCGM-100-2008, Section 5.2.2].

    """
    w = _values(weights, "weights", 1)
    s = _covariance(covariance, len(w))
    return tuple(
        math.fsum(s[i][j] * w[j] for j in range(len(w))) for i in range(len(w))
    )


@_equation("EQ-MEAS-GUM-028")
def _vertex(
    h1: float, h2: float, y0: float, y1: float, y2: float
) -> tuple[float, float, float, float]:
    """Return the parabola coefficients through three samples.

    The parabola is ``p(s) = y1 + b s + c s^2`` with ``s = t - t_k``.

    Args:
        h1: ``t_k - t_{k-1}``.
        h2: ``t_{k+1} - t_k``.
        y0: Value at ``t_{k-1}``.
        y1: Value at ``t_k``.
        y2: Value at ``t_{k+1}``.

    Returns:
        ``(b, c, s_star, p_star)`` with ``s* = -b / (2c)`` and
        ``p* = y1 - b^2 / (4c)``; the last two are ``nan`` if ``c == 0``.

    References:
        [EQ-MEAS-GUM-028]; derived here (divided differences of the three
        samples).

    """
    d1 = (y1 - y0) / h1
    d2 = (y2 - y1) / h2
    c = (d2 - d1) / (h1 + h2)
    b = d1 + c * h1
    if c == 0.0:
        return b, c, math.nan, math.nan
    return b, c, -b / (2.0 * c), y1 - b * b / (4.0 * c)


@_equation("EQ-MEAS-GUM-028")
def _sensitivities(
    h1: float, h2: float, b: float, c: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return the gradients of the vertex time and value.

    Args:
        h1: ``t_k - t_{k-1}``.
        h2: ``t_{k+1} - t_k``.
        b: Linear coefficient of the parabola.
        c: Quadratic coefficient (negative).

    Returns:
        ``(grad s*, grad p*)`` with respect to ``(y_{k-1}, y_k, y_{k+1})``.

    References:
        [EQ-MEAS-GUM-028]; derived here: ``dc = (1/h1, -1/h1 - 1/h2, 1/h2) /
        (h1 + h2)``, ``db = (-1/h1, 1/h1, 0) + h1 dc``,
        ``ds* = -db / (2c) + b dc / (2 c^2)`` and
        ``dp* = e_k - b db / (2c) + b^2 dc / (4 c^2)``.

    """
    big = h1 + h2
    dc = (1.0 / h1 / big, (-1.0 / h1 - 1.0 / h2) / big, 1.0 / h2 / big)
    db = (-1.0 / h1 + h1 * dc[0], 1.0 / h1 + h1 * dc[1], h1 * dc[2])
    ds = tuple(-db[i] / (2.0 * c) + b * dc[i] / (2.0 * c * c) for i in range(3))
    dp = tuple(
        (1.0 if i == 1 else 0.0) - b * db[i] / (2.0 * c) + b * b * dc[i] / (4.0 * c * c)
        for i in range(3)
    )
    return (ds[0], ds[1], ds[2]), (dp[0], dp[1], dp[2])


@_equation("EQ-MEAS-GUM-028")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, Eq. (10)",
    review="equation_read",
    relation="background",
    note=(
        "Supplies first-order sensitivity propagation; the local interpolation "
        "determines peak geometry."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Section 6.3.1.3, Eq. (8)",
    review="equation_read",
    relation="background",
    note=(
        "The published covariance law applies after local differentiation of "
        "the peak interpolation."
    ),
)
@_scientific_method("uncertis.peak_of_curve", operation="uq.functional.curve_peak")
def peak_of_curve(
    grid: Sequence[float],
    y: Sequence[float],
    covariance: Sequence[Sequence[float]] | None = None,
    *,
    index: int | None = None,
    tie_tol: float = 0.0,
) -> PeakEstimate:
    """Locate the peak of a sampled curve and propagate its uncertainty.

    The selected sample is the first maximum (or ``index``). With a unique
    interior maximum whose triplet is concave, the vertex of the parabola
    through ``(t_{k-1}, t_k, t_{k+1})`` gives the time and value; the
    first-order covariance uses the three-sample sub-block of ``covariance``
    and is conditional on ``k``.

    Args:
        grid: Strictly increasing sample points (not necessarily equally
            spaced), at least three for an interpolation.
        y: Sample values.
        covariance: Full ``m x m`` covariance of ``y`` or ``None``.
        index: Peak sample to use instead of the maximum (a local peak); it
            is flagged ``"tie"`` only if another sample equals it.
        tie_tol: Samples within ``tie_tol`` of the maximum count as tied
            (``0`` means exact equality).

    Returns:
        A :class:`PeakEstimate`. The interpolation is refused (``reason``
        explains) for a tie, a boundary maximum or ``c >= 0``; the sample
        maximum and its uncertainty are still returned.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-GUM-028].

    References:
        [REF-JCGM-100-2008, Section 5.1], [REF-JCGM-102-2011].

    """
    t = _grid(grid)
    values = _values(y, "y", 2)
    m = len(t)
    if len(values) != m:
        raise ValueError("y must match the grid")
    if tie_tol < 0.0 or not math.isfinite(tie_tol):
        raise ValueError("tie_tol must be finite and nonnegative")
    s = None if covariance is None else _covariance(covariance, m)
    if index is None:
        k = max(range(m), key=lambda j: (values[j], -j))
    elif 0 <= index < m:
        k = index
    else:
        raise ValueError("index is outside the grid")
    ties = tuple(j for j in range(m) if values[j] >= values[k] - tie_tol)
    flags: list[str] = []
    reasons: list[str] = []
    if len(ties) > 1:
        flags.append("tie")
        reasons.append(
            f"the maximum is attained at samples {list(ties)}; the time of the "
            "peak is not identified"
        )
    if k == 0 or k == m - 1:
        flags.append("boundary")
        reasons.append(
            "the maximum is at the end of the record; the peak may lie "
            "outside it and a parabola would extrapolate"
        )
    u_k = None if s is None else math.sqrt(max(s[k][k], 0.0))
    if 0 < k < m - 1:
        h1 = t[k] - t[k - 1]
        h2 = t[k + 1] - t[k]
        b, c, s_star, p_star = _vertex(h1, h2, values[k - 1], values[k], values[k + 1])
        if not c < 0.0:
            flags.append("non_concave")
            reasons.append(
                "the triplet is not concave (second difference "
                f"{c:.6g} >= 0); a parabola has no maximum there"
            )
    else:
        h1 = h2 = b = c = s_star = p_star = math.nan
    if reasons:
        return PeakEstimate(
            index=k,
            grid_time=t[k],
            sample_max=values[k],
            tie_indices=ties,
            flags=tuple(flags),
            interpolated=False,
            reason="; ".join(reasons),
            time=t[k],
            value=values[k],
            time_uncertainty=None,
            value_uncertainty=u_k,
            covariance=None,
            sensitivities=None,
        )
    grad_t, grad_p = _sensitivities(h1, h2, b, c)
    u_t: float | None = None
    u_p: float | None = None
    cov = None
    if s is not None:
        sub = tuple(tuple(s[k - 1 + i][k - 1 + j] for j in range(3)) for i in range(3))
        vtt = _quad_form(grad_t, sub, grad_t)
        vtp = _quad_form(grad_t, sub, grad_p)
        vpp = _quad_form(grad_p, sub, grad_p)
        u_t = math.sqrt(max(vtt, 0.0))
        u_p = math.sqrt(max(vpp, 0.0))
        cov = ((vtt, vtp), (vtp, vpp))
    return PeakEstimate(
        index=k,
        grid_time=t[k],
        sample_max=values[k],
        tie_indices=ties,
        flags=(),
        interpolated=True,
        reason=None,
        time=t[k] + s_star,
        value=p_star,
        time_uncertainty=u_t,
        value_uncertainty=u_p,
        covariance=cov,
        sensitivities=(grad_t, grad_p),
    )


@_equation("EQ-MEAS-GUM-028")
@_source(
    "REF-JCGM-102-2011",
    where="Section 6.3.1.3, Eq. (8)",
    review="equation_read",
    relation="background",
    note=(
        "The vector covariance law is the propagation step; the peak "
        "interpolation and sensitivities are local."
    ),
)
@_scientific_method(
    "uncertis.peak_functional_covariance", operation="uq.functional.peak_covariance"
)
def peak_functional_covariance(
    peak: PeakEstimate,
    weights: Sequence[float],
    covariance: Sequence[Sequence[float]],
) -> tuple[float, float]:
    """Return the covariance of an interpolated peak with a functional.

    Args:
        peak: An interpolated :class:`PeakEstimate`.
        weights: Weights ``w`` of a linear functional (an integral).
        covariance: The full sample covariance used for the peak.

    Returns:
        ``(cov(t*, w^T y), cov(p*, w^T y))`` equal to
        ``g^T (S w)_{k-1..k+1}`` with ``g`` the sensitivities (first order,
        conditional on the selected index).

    Raises:
        ValueError: If the peak was refused or the sizes disagree.

    Equation:
        [EQ-MEAS-GUM-028].

    References:
        [REF-JCGM-102-2011] (covariance of two outputs of one model).

    """
    if not peak.interpolated or peak.sensitivities is None:
        raise ValueError(
            "the peak was not interpolated: " + (peak.reason or "no sensitivities")
        )
    sw = functional_sample_covariance(weights, covariance)
    k = peak.index
    part = sw[k - 1 : k + 2]
    gt, gp = peak.sensitivities
    return (
        math.fsum(a * b for a, b in zip(gt, part, strict=True)),
        math.fsum(a * b for a, b in zip(gp, part, strict=True)),
    )


@_source(
    "REF-JCGM-101-2008",
    where="Section 7.6, Eqs. (16) and (17), pp. 29–30",
    review="equation_read",
    relation="background",
)
def _mean_sd(xs: Sequence[float]) -> tuple[float, float]:
    """Return the mean and the sample standard deviation.

    Args:
        xs: Values.

    Returns:
        ``(mean, sd)``; ``sd`` is ``nan`` for fewer than two values.

    References:
        [REF-JCGM-101-2008]. The sample mean and variance are evaluated.

    """
    n = len(xs)
    if n == 0:
        return math.nan, math.nan
    mean = math.fsum(xs) / n
    if n < 2:
        return mean, math.nan
    return mean, math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / (n - 1))


@_equation("EQ-MEAS-GUM-029")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 7.3-7.5",
    review="locator_checked",
    relation="background",
    note=(
        "Evaluates a scalar model output per trial; using the peak of a sampled "
        "curve is the local model."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Sections 7.4.1 and 7.5",
    review="locator_checked",
    relation="background",
    note=(
        "Applies sample-by-sample model evaluation and empirical summarization "
        "to a curve peak."
    ),
)
@_scientific_method("uncertis.peak_monte_carlo", operation="uq.monte_carlo.peak_check")
def peak_monte_carlo(
    grid: Sequence[float],
    y: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    draws: int = 20000,
    seed: int | RandomStream = 0,
    tie_tol: float = 0.0,
) -> PeakMonteCarlo:
    """Check the first-order peak by drawing whole curves.

    Every draw ``y* ~ N(y, S)`` re-selects its maximum, so the result
    includes the effect of the maximum moving to a neighbouring sample.

    Args:
        grid: Sample points.
        y: Curve estimate (the mean of the draws).
        covariance: Full sample covariance.
        draws: Number of curves, at least 2.
        seed: Root seed or stream.
        tie_tol: Tie tolerance, as in :func:`peak_of_curve`.

    Returns:
        A :class:`PeakMonteCarlo`; refused draws are counted, not dropped.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-GUM-029].

    References:
        [REF-JCGM-101-2008], [REF-JCGM-102-2011].

    """
    t = _grid(grid)
    values = _values(y, "y", 2)
    s = _covariance(covariance, len(t))
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
        raise ValueError("draws must be an integer of at least 2")
    estimate = peak_of_curve(t, values, s, tie_tol=tie_tol)
    times: list[float] = []
    vals: list[float] = []
    maxima: list[float] = []
    changed = 0
    for sample in draw_multivariate_normal(values, s, draws, seed):
        pk = peak_of_curve(t, sample, None, tie_tol=tie_tol)
        maxima.append(pk.sample_max)
        changed += pk.index != estimate.index
        if pk.interpolated:
            times.append(pk.time)
            vals.append(pk.value)
    tm, ts = _mean_sd(times)
    vm, vs = _mean_sd(vals)
    mm, ms = _mean_sd(maxima)
    n = len(times)
    root = math.sqrt(n) if n else math.nan
    return PeakMonteCarlo(
        draws=draws,
        n_interpolated=n,
        n_refused=draws - n,
        index_changed_fraction=changed / draws,
        time_mean=tm,
        time_sd=ts,
        value_mean=vm,
        value_sd=vs,
        time_mcse=ts / root,
        value_mcse=vs / root,
        sample_max_mean=mm,
        sample_max_sd=ms,
    )


@_equation("EQ-MEAS-GUM-029")
def _coverage(
    quantity: str,
    level: float,
    replications: int,
    hits: int,
    evaluated: int,
    truth: float,
) -> CurveFunctionalCoverage:
    """Assemble a coverage record with its binomial standard error.

    Args:
        quantity: Label.
        level: Nominal level.
        replications: Simulated records.
        hits: Intervals holding the truth.
        evaluated: Intervals stated.
        truth: Known value.

    Returns:
        The record.

    References:
        [EQ-MEAS-GUM-029]. The binomial standard error
        ``sqrt(p (1 - p) / n)`` with the nominal level ``p`` is evaluated.

    """
    cov = hits / evaluated if evaluated else math.nan
    mcse = math.sqrt(level * (1.0 - level) / evaluated) if evaluated else math.nan
    z = (cov - level) / mcse if evaluated and mcse > 0.0 else 0.0
    return CurveFunctionalCoverage(
        quantity, level, replications, evaluated, cov, mcse, z, truth
    )


@_equation("EQ-MEAS-GUM-029")
def _level(level: float, replications: int) -> float:
    """Validate the level and the number of replications.

    Args:
        level: Nominal coverage in ``(0, 1)``.
        replications: Number of records, at least 2.

    Returns:
        The two-sided normal quantile of ``level``.

    Raises:
        ValueError: If invalid.

    References:
        [EQ-MEAS-GUM-029]. The normal quantile is evaluated.

    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or replications < 2:
        raise ValueError("replications must be an integer of at least 2")
    return _NORMAL.inv_cdf(0.5 + level / 2.0)


@_equation("EQ-MEAS-GUM-029")
@_source(
    "REF-JCGM-100-2008",
    where="Section 6",
    review="locator_checked",
    relation="background",
    note=(
        "Section 6 defines expanded uncertainty. No matching repeated-coverage study "
        "for an integral of a sampled curve was located. Locator read in the archived "
        "open-access copy (www.bipm.org)."
    ),
)
@_source(
    "REF-JCGM-101-2008",
    where="Sections 8.1–8.2",
    review="locator_checked",
    relation="background",
    note=(
        "The GUM comparison procedure does not supply this curve-integral "
        "repeated-coverage experiment. Locator read in the archived open-access copy "
        "(www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.integral_coverage_study", operation="uq.coverage.curve_functional_study"
)
def integral_coverage_study(
    grid: Sequence[float],
    true_curve: Callable[[float], float],
    true_integral: float,
    covariance: Sequence[Sequence[float]],
    *,
    rule: str = "simpson",
    level: float = 0.95,
    replications: int = 2000,
    seed: int | RandomStream = 0,
) -> CurveFunctionalCoverage:
    """Check the coverage of ``w^T y +- k u`` on a curve with a known integral.

    Args:
        grid: Sample points.
        true_curve: The noise-free curve.
        true_integral: Its exact integral over the grid span.
        covariance: Noise covariance of the samples.
        rule: Quadrature rule; for the coverage to test only the noise it
            should be exact for ``true_curve`` (Simpson for a cubic).
        level: Nominal level.
        replications: Simulated records.
        seed: Root seed or stream.

    Returns:
        The coverage with its binomial standard error.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-GUM-029].

    References:
        [REF-JCGM-101-2008], [REF-JCGM-100-2008, Section 6].

    """
    t = _grid(grid)
    k = _level(level, replications)
    mean = [true_curve(x) for x in t]
    hits = 0
    for sample in draw_multivariate_normal(mean, covariance, replications, seed):
        q = integral_of_curve(t, sample, covariance, rule=rule)
        assert q.standard_uncertainty is not None
        hits += abs(q.value - true_integral) <= k * q.standard_uncertainty
    return _coverage("integral", level, replications, hits, replications, true_integral)


@_equation("EQ-MEAS-GUM-029")
@_source(
    "REF-JCGM-100-2008",
    where="Section 6",
    review="locator_checked",
    relation="background",
    note=(
        "Section 6 gives coverage guidance. A matching repeated-coverage study for a "
        "sampled curve peak was not located. Locator read in the archived open-access "
        "copy (www.bipm.org)."
    ),
)
@_source(
    "REF-JCGM-101-2008",
    where="Sections 8.1–8.2",
    review="locator_checked",
    relation="background",
    note=(
        "The GUM comparison procedure does not supply this curve-peak "
        "repeated-coverage experiment. Locator read in the archived open-access copy "
        "(www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.peak_coverage_study", operation="uq.coverage.curve_functional_study"
)
def peak_coverage_study(
    grid: Sequence[float],
    true_curve: Callable[[float], float],
    true_time: float,
    true_value: float,
    covariance: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    replications: int = 2000,
    seed: int | RandomStream = 0,
) -> tuple[CurveFunctionalCoverage, CurveFunctionalCoverage]:
    """Check the coverage of the first-order peak intervals on a known curve.

    Each record draws a noisy curve, selects its maximum, interpolates and
    states ``t* +- k u(t*)`` and ``p* +- k u(p*)``; refused records state no
    interval and are excluded from ``evaluated``.

    Args:
        grid: Sample points.
        true_curve: The noise-free curve; if it is a parabola near the peak
            the interpolation itself has no bias.
        true_time: Its exact peak time.
        true_value: Its exact peak value.
        covariance: Noise covariance of the samples.
        level: Nominal level.
        replications: Simulated records.
        seed: Root seed or stream.

    Returns:
        ``(time coverage, value coverage)``.

    Raises:
        ValueError: If an input is invalid.

    Equation:
        [EQ-MEAS-GUM-029].

    References:
        [REF-JCGM-101-2008], [REF-JCGM-100-2008, Section 6].

    """
    t = _grid(grid)
    k = _level(level, replications)
    mean = [true_curve(x) for x in t]
    ev = ht = hv = 0
    for sample in draw_multivariate_normal(mean, covariance, replications, seed):
        pk = peak_of_curve(t, sample, covariance)
        if not pk.interpolated:
            continue
        assert pk.time_uncertainty is not None
        assert pk.value_uncertainty is not None
        ev += 1
        ht += abs(pk.time - true_time) <= k * pk.time_uncertainty
        hv += abs(pk.value - true_value) <= k * pk.value_uncertainty
    return (
        _coverage("peak_time", level, replications, ht, ev, true_time),
        _coverage("peak_value", level, replications, hv, ev, true_value),
    )
