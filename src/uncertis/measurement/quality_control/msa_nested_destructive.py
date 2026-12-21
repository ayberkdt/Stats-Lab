"""Intervals for nested and destructive gauge layouts.

Two layouts in which the same part cannot be measured by every operator or
more than once:

- **nested**: operators measure different parts (parts nested in operators),
  ``y_ijk = mu + O_i + P(O)_ij + e_ijk``; the components are estimated by the ANOVA of
  :func:`uncertis.measurement.quality_control.msa_intervals.nested_gauge_study` and here
  receive Satterthwaite intervals for each component, for the gauge and total variances
  and for the gauge, part and operator shares of the total [EQ-MEAS-MSA-030];
- **destructive**: each part is read once and destroyed, so the batch is the
  sampling unit, ``y_ij = mu + B_i + w_ij`` with ``w_ij`` the sum of the
  part-to-part variation inside a batch and the repeatability. Only the sum
  ``sigma_w^2 = sigma_P(B)^2 + sigma_e^2`` is identified; the repeatability
  alone is bounded between 0 and ``sigma_w^2`` unless a separate repeated
  study supplies it [EQ-MEAS-MSA-031], [EQ-MEAS-MSA-032].

Every interval carries the name of its construction; no interval is exact
except where the module says so.

References:
    [EQ-MEAS-MSA-030], [EQ-MEAS-MSA-031], [EQ-MEAS-MSA-032],
    [REF-SATTERTHWAITE-1946].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.quality_control.msa_intervals import (
    ComponentInterval,
    NestedGaugeStudy,
    nested_gauge_study,
)
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import ChiSquare, FisherF, StudentT

__all__ = [
    "DestructiveGaugeStudy",
    "DestructiveIntervals",
    "NestedIntervals",
    "destructive_gauge_intervals",
    "destructive_gauge_study",
    "nested_gauge_intervals",
    "satterthwaite_interval",
    "share_interval",
]

_SCAN = 40


@_equation("EQ-MEAS-MSA-030")
def _level(level: float) -> float:
    """Validate a coverage probability strictly inside ``(0, 1)``.

    Args:
        level: Coverage probability.

    Returns:
        ``level`` as a float.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1.

    References:
        [EQ-MEAS-MSA-030]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return p


@_equation("EQ-MEAS-MSA-030")
def _checked_terms(
    mean_squares: Sequence[float], dof: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Validate mean squares and their degrees of freedom.

    Args:
        mean_squares: Observed mean squares.
        dof: Degrees of freedom.

    Returns:
        Both as lists of floats.

    Raises:
        ValueError: If the lengths differ, the sequence is empty, a mean
            square is negative or a degree of freedom is not positive.

    References:
        [EQ-MEAS-MSA-030]. No mathematical equation is evaluated.

    """
    if len(mean_squares) != len(dof) or len(mean_squares) == 0:
        raise ValueError("mean_squares and dof must be non-empty and equally long")
    ms = [require_finite_real(v, name="mean square") for v in mean_squares]
    nu = [require_finite_real(v, name="dof") for v in dof]
    if any(v < 0.0 for v in ms):
        raise ValueError("mean squares must be non-negative")
    if any(not v > 0.0 for v in nu):
        raise ValueError("degrees of freedom must be positive")
    return ms, nu


@_equation("EQ-MEAS-MSA-030")
@_source("REF-SATTERTHWAITE-1946", where=None, relation="background")
def _satterthwaite_dof(terms: Sequence[float], dof: Sequence[float]) -> float:
    """Return the Satterthwaite degrees of freedom of ``sum terms``.

    Args:
        terms: The products ``c_k MS_k`` (signed).
        dof: Degrees of freedom of the mean squares.

    Returns:
        ``(sum terms)^2 / sum (terms_k^2 / dof_k)``.

    References:
        [EQ-MEAS-MSA-030], [REF-SATTERTHWAITE-1946] (not read).

    """
    total = math.fsum(terms)
    denom = math.fsum(t * t / v for t, v in zip(terms, dof, strict=True))
    return total * total / denom


@_equation("EQ-MEAS-MSA-030")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. The exact location of the "
        "moment-matched chi-square approximation and its conditions was not "
        "verified."
    ),
)
@_scientific_method(
    "uncertis.satterthwaite_interval",
    operation="measurement.quality_control.mean_square_combination_interval",
)
def satterthwaite_interval(
    mean_squares: Sequence[float],
    dof: Sequence[float],
    coefficients: Sequence[float],
    *,
    level: float = 0.95,
    name: str = "linear combination",
) -> ComponentInterval:
    """Return the Satterthwaite interval of a linear combination of variances.

    For independent ``MS_k = E_k chi^2_(nu_k) / nu_k`` and
    ``theta = sum c_k E_k`` estimated by ``L = sum c_k MS_k``, the law of
    ``L`` is approximated by ``theta chi^2_nu / nu`` with ``nu`` chosen to
    match the mean and variance, ``nu = (sum c_k E_k)^2 / sum (c_k E_k)^2 /
    nu_k``, the ``E_k`` replaced by ``MS_k``. The interval is
    ``nu L / chi^2_(nu, (1+p)/2)`` to ``nu L / chi^2_(nu, (1-p)/2)``. With a
    single term it is the exact chi-square interval. Coefficients of both
    signs are allowed; the approximation is then rougher, which is why the
    simulated coverage is reported with it. When ``L <= 0`` no pivot
    exists: the lower end is 0 and the upper end is the Satterthwaite upper
    end of the positive-coefficient part, which bounds ``theta`` from above
    because the omitted terms are subtracted.

    Args:
        mean_squares: Observed mean squares, non-negative.
        dof: Their degrees of freedom, positive.
        coefficients: Coefficients ``c_k`` (any sign), not all zero.
        level: Coverage probability in ``(0, 1)``.
        name: Name of the quantity in the result.

    Returns:
        The interval labelled ``"Satterthwaite"``; the estimate is ``L``
        (not clipped) and the lower end is cut at zero.

    Raises:
        ValueError: On invalid inputs.

    Equation:
        [EQ-MEAS-MSA-030].

    References:
        [REF-SATTERTHWAITE-1946] (not read; the construction is derived
        here and checked by simulation).

    """
    p = _level(level)
    ms, nu = _checked_terms(mean_squares, dof)
    if len(coefficients) != len(ms):
        raise ValueError("one coefficient per mean square is required")
    c = [require_finite_real(v, name="coefficient") for v in coefficients]
    if all(v == 0.0 for v in c):
        raise ValueError("at least one coefficient must be non-zero")
    terms = [a * b for a, b in zip(c, ms, strict=True)]
    estimate = math.fsum(terms)
    notes: list[str] = []
    if estimate > 0.0:
        used, used_dof, value = terms, nu, estimate
    else:
        pos = [(t, v) for t, v in zip(terms, nu, strict=True) if t > 0.0]
        if not pos:
            return ComponentInterval(
                name,
                estimate,
                0.0,
                0.0,
                p,
                "Satterthwaite",
                ("every term is non-positive: the upper end is 0",),
            )
        used = [t for t, _ in pos]
        used_dof = [v for _, v in pos]
        value = math.fsum(used)
        notes.append(
            "the estimate is not positive: the upper end bounds the "
            "positive-coefficient part and the lower end is 0"
        )
    df = _satterthwaite_dof(used, used_dof)
    dist = ChiSquare(df)
    q_low = float(dist.quantile(0.5 - p / 2.0))
    q_high = float(dist.quantile(0.5 + p / 2.0))
    lower = 0.0
    if q_low > 0.0 and q_high > 0.0:
        upper = df * value / q_low
        if estimate > 0.0:
            lower = df * value / q_high
        if len(ms) > 1 and any(v < 0.0 for v in c):
            notes.append("coefficients of both signs: approximate, not exact")
    else:
        upper = math.inf
        notes.append(
            "the approximating degrees of freedom are too small for a "
            "bounded interval: the upper end is infinite"
        )
    return ComponentInterval(
        name, estimate, lower, upper, p, "Satterthwaite", tuple(notes)
    )


@_equation("EQ-MEAS-MSA-030")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. No primary passage was "
        "verified for inverting intervals of signed combinations to bound a "
        "variance ratio."
    ),
)
@_scientific_method(
    "uncertis.share_interval",
    operation="measurement.quality_control.variance_share_interval",
)
def share_interval(
    mean_squares: Sequence[float],
    dof: Sequence[float],
    numerator: Sequence[float],
    denominator: Sequence[float],
    *,
    level: float = 0.95,
    name: str = "share",
) -> ComponentInterval:
    """Return an interval for a share ``sum a_k E_k / sum b_k E_k`` in ``[0, 1]``.

    The share is a ratio of two linear combinations of the same independent
    mean squares, with the numerator contained in the denominator (so the
    share lies in ``[0, 1]``). For a trial ``theta`` let
    ``d_k = a_k - theta b_k`` and ``D = sum d_k MS_k``, which has mean zero
    at the true share. The statistic ``|D| / se`` with
    ``se^2 = 2 sum d_k^2 MS_k^2 / nu_k`` is compared with the Student
    quantile on the Satterthwaite-type degrees of freedom
    ``(sum s_k)^2 / sum (s_k^2 / nu_k)``, ``s_k = d_k^2 MS_k^2 / nu_k``.
    The interval is the connected set of accepted ``theta`` in ``[0, 1]``
    that contains the estimate (derived here, a heuristic whose simulated
    coverage is reported); if the clipped estimate is itself rejected, the
    hull of the accepted points on a grid of 41 values is reported.

    Args:
        mean_squares: Observed mean squares.
        dof: Their degrees of freedom.
        numerator: Coefficients ``a_k``.
        denominator: Coefficients ``b_k``; the denominator estimate must be
            positive.
        level: Coverage probability.
        name: Name of the quantity.

    Returns:
        The interval labelled ``"Wald-Satterthwaite inversion"``; the
        estimate is the ratio clipped to ``[0, 1]``.

    Raises:
        ValueError: On invalid inputs or a non-positive denominator.

    Equation:
        [EQ-MEAS-MSA-030].

    References:
        [REF-SATTERTHWAITE-1946] (not read; derived here).

    """
    p = _level(level)
    ms, nu = _checked_terms(mean_squares, dof)
    a = [require_finite_real(v, name="numerator") for v in numerator]
    b = [require_finite_real(v, name="denominator") for v in denominator]
    if not len(a) == len(b) == len(ms):
        raise ValueError("coefficient lists must match the mean squares")
    den = math.fsum(x * m for x, m in zip(b, ms, strict=True))
    if not den > 0.0:
        raise ValueError("the denominator estimate must be positive")
    num = math.fsum(x * m for x, m in zip(a, ms, strict=True))
    estimate = min(1.0, max(0.0, num / den))
    quantile = 0.5 + p / 2.0

    def excess(theta: float) -> float:
        """Return ``|D| / se`` minus the critical Student value at ``theta``.

        Args:
            theta: Trial share.

        Returns:
            A non-positive value when ``theta`` is accepted.

        References:
            [EQ-MEAS-MSA-030].

        """
        d = [x - theta * y for x, y in zip(a, b, strict=True)]
        stat = math.fsum(k * m for k, m in zip(d, ms, strict=True))
        s = [(k * m) ** 2 / v for k, m, v in zip(d, ms, nu, strict=True)]
        total = math.fsum(s)
        if total <= 0.0:
            return -1.0
        df = total * total / math.fsum(t * t / v for t, v in zip(s, nu, strict=True))
        se = math.sqrt(2.0 * total)
        return abs(stat) / se - float(StudentT(df).quantile(quantile))

    notes: list[str] = []

    def refine(outside: float, inside: float) -> float:
        """Return the boundary between a rejected and an accepted share.

        Args:
            outside: Rejected value.
            inside: Accepted value.

        Returns:
            The root of ``excess`` between them.

        References:
            [EQ-MEAS-MSA-030].

        """
        return float(brent_root(excess, outside, inside, tolerance=1e-10).root)

    if excess(estimate) <= 0.0:
        lower = 0.0 if excess(0.0) <= 0.0 else refine(0.0, estimate)
        upper = 1.0 if excess(1.0) <= 0.0 else refine(1.0, estimate)
    else:
        grid = [i / _SCAN for i in range(_SCAN + 1)]
        accepted = [t for t in grid if excess(t) <= 0.0]
        if not accepted:
            notes.append("no trial value was accepted: the estimate is reported")
            lower = upper = estimate
        else:
            lower, upper = accepted[0], accepted[-1]
            notes.append("the estimate was clipped: the grid hull is reported")
    return ComponentInterval(
        name,
        estimate,
        lower,
        upper,
        p,
        "Wald-Satterthwaite inversion",
        tuple(notes),
    )


# ------------------------------------------------------------- nested layout


@dataclass(frozen=True)
class NestedIntervals:
    """Intervals for the components and shares of a nested gauge study.

    Attributes:
        study: The ANOVA of the layout.
        level: Coverage probability.
        components: Intervals for ``"repeatability"``, ``"part"``,
            ``"operator"``, ``"gauge"`` (repeatability plus operator) and
            ``"total"``.
        shares: Intervals for the shares ``"gauge"``, ``"part"`` and
            ``"operator"`` of the total variance.
        notes: Warnings that belong next to the intervals.

    References:
        [EQ-MEAS-MSA-030].

    """

    study: NestedGaugeStudy
    level: float
    components: dict[str, ComponentInterval]
    shares: dict[str, ComponentInterval]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-030")
def _nested_coefficients(
    r: int, b: int, repeat: float, part: float, operator: float
) -> list[float]:
    """Return the mean-square coefficients of a combination of components.

    Args:
        r: Replicates per part.
        b: Parts per operator.
        repeat: Coefficient of ``sigma_e^2``.
        part: Coefficient of ``sigma_P(O)^2``.
        operator: Coefficient of ``sigma_O^2``.

    Returns:
        ``[c_E, c_P(O), c_O]`` with
        ``theta = repeat sigma_e^2 + part sigma_P^2 + operator sigma_O^2 =
        c_E E_E + c_P E_P + c_O E_O``.

    References:
        [EQ-MEAS-MSA-030].

    """
    return [
        repeat - part / r,
        part / r - operator / (b * r),
        operator / (b * r),
    ]


@_equation("EQ-MEAS-MSA-030")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. The nested gauge's signed "
        "mean-square combinations and approximated degrees of freedom were not "
        "checked against it."
    ),
)
@_scientific_method(
    "uncertis.nested_gauge_intervals",
    operation="measurement.gauge.variance_component_intervals",
)
def nested_gauge_intervals(
    y: Sequence[Sequence[Sequence[float]]] | NestedGaugeStudy,
    *,
    level: float = 0.95,
) -> NestedIntervals:
    """Return Satterthwaite intervals for a balanced nested gauge study.

    With ``E_E = sigma_e^2``, ``E_P = sigma_e^2 + r sigma_P^2`` and
    ``E_O = E_P + b r sigma_O^2`` every component and every sum of
    components is a linear combination of the three expected mean squares,
    so :func:`satterthwaite_interval` applies. The shares of the total
    variance use :func:`share_interval`. The gauge variance of a nested
    layout is ``sigma_e^2 + sigma_O^2`` and the operator component is
    separated from the part variation only through the nesting.

    Args:
        y: ``y[i][j][k]`` as for
            :func:`~uncertis.measurement.quality_control.msa_intervals.nested_gauge_study`,
            or an already computed study.
        level: Coverage probability.

    Returns:
        The labelled intervals.

    Raises:
        ValueError: If the data are invalid.

    Equation:
        [EQ-MEAS-MSA-030].

    References:
        [REF-SATTERTHWAITE-1946] (not read; derived here).

    """
    p = _level(level)
    study = y if isinstance(y, NestedGaugeStudy) else nested_gauge_study(y)
    r, b = study.replicates, study.parts_per_operator
    order = ("E", "P(O)", "O")
    ms = [study.mean_squares[k] for k in order]
    nu = [float(study.degrees_of_freedom[k]) for k in order]
    spec = {
        "repeatability": (1.0, 0.0, 0.0),
        "part": (0.0, 1.0, 0.0),
        "operator": (0.0, 0.0, 1.0),
        "gauge": (1.0, 0.0, 1.0),
        "total": (1.0, 1.0, 1.0),
    }
    components = {
        key: satterthwaite_interval(
            ms, nu, _nested_coefficients(r, b, *w), level=p, name=key
        )
        for key, w in spec.items()
    }
    total = _nested_coefficients(r, b, 1.0, 1.0, 1.0)
    share_spec = {
        "gauge": (1.0, 0.0, 1.0),
        "part": (0.0, 1.0, 0.0),
        "operator": (0.0, 0.0, 1.0),
    }
    shares = {
        key: share_interval(
            ms, nu, _nested_coefficients(r, b, *w), total, level=p, name=key
        )
        for key, w in share_spec.items()
    }
    notes = [
        "Satterthwaite intervals are approximate: the repeatability interval "
        "is exact, the others are not, and their simulated coverage is "
        "reported in the tests",
    ]
    if study.negative_components:
        notes.append(f"raw negative estimates: {', '.join(study.negative_components)}")
    return NestedIntervals(study, p, components, shares, tuple(notes))


# --------------------------------------------------------- destructive layout


@dataclass(frozen=True)
class DestructiveGaugeStudy:
    """ANOVA of a destructive layout with batches as the sampling unit.

    Model ``y_ij = mu + B_i + w_ij`` for ``m`` batches and ``n`` parts per
    batch, each part read once.

    Attributes:
        batches: Number of batches ``m``.
        parts_per_batch: Parts ``n`` per batch.
        mean_squares: ``MS_B`` (between batches) and ``MS_W`` (within).
        degrees_of_freedom: ``m - 1`` and ``m (n - 1)``.
        batch_component: ``(MS_B - MS_W) / n``, unconstrained.
        within_component: ``MS_W``, the sum of part-to-part variation inside
            a batch and the repeatability.
        grand_mean: Mean of all readings.

    References:
        [EQ-MEAS-MSA-031].

    """

    batches: int
    parts_per_batch: int
    mean_squares: dict[str, float]
    degrees_of_freedom: dict[str, int]
    batch_component: float
    within_component: float
    grand_mean: float

    @_equation("EQ-MEAS-MSA-031")
    def expected_mean_squares(
        self, batch: float, part: float, repeatability: float
    ) -> dict[str, float]:
        """Return the expected mean squares for given variance components.

        The part-to-part and repeatability variances enter only through their
        sum, which is the non-identifiability of the layout.

        Args:
            batch: ``sigma_B^2``.
            part: Part-to-part variance inside a batch.
            repeatability: ``sigma_e^2``.

        Returns:
            ``E(MS_W) = sigma_P^2 + sigma_e^2`` and
            ``E(MS_B) = E(MS_W) + n sigma_B^2``.

        References:
            [EQ-MEAS-MSA-031].

        """
        within = part + repeatability
        return {"W": within, "B": within + self.parts_per_batch * batch}


@_equation("EQ-MEAS-MSA-031")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.destructive_gauge_study",
    operation="measurement.quality_control.destructive_variance_components",
)
def destructive_gauge_study(y: Sequence[Sequence[float]]) -> DestructiveGaugeStudy:
    """Fit the balanced one-way layout of a destructive study by ANOVA.

    Args:
        y: ``y[i][j]`` for batch ``i`` and part ``j`` of that batch, each
            part read once; balanced, at least two batches and two parts.

    Returns:
        The ANOVA table and the two identifiable components.

    Raises:
        ValueError: If the array is ragged, too small or not finite.

    Equation:
        [EQ-MEAS-MSA-031].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992] (not read for this record).

    """
    m = len(y)
    if m < 2:
        raise ValueError("a destructive study needs at least two batches")
    n = len(y[0])
    if n < 2:
        raise ValueError("a destructive study needs at least two parts per batch")
    if any(len(row) != n for row in y):
        raise ValueError("the study must be balanced")
    data = [[require_finite_real(v, name="reading") for v in row] for row in y]
    means = [math.fsum(row) / n for row in data]
    grand = math.fsum(means) / m
    ss_b = n * math.fsum((v - grand) ** 2 for v in means)
    ss_w = math.fsum((v - means[i]) ** 2 for i, row in enumerate(data) for v in row)
    df = {"B": m - 1, "W": m * (n - 1)}
    ms = {"B": ss_b / df["B"], "W": ss_w / df["W"]}
    return DestructiveGaugeStudy(m, n, ms, df, (ms["B"] - ms["W"]) / n, ms["W"], grand)


@dataclass(frozen=True)
class DestructiveIntervals:
    """Intervals for a destructive study and what the layout cannot identify.

    Attributes:
        study: The ANOVA of the layout.
        level: Coverage probability.
        within: Interval for ``sigma_w^2 = sigma_P(B)^2 + sigma_e^2`` (exact,
            chi-square).
        batch: Interval for ``sigma_B^2`` (Satterthwaite).
        total: Interval for ``sigma_B^2 + sigma_w^2`` (Satterthwaite).
        batch_share: Exact interval for ``sigma_B^2 / (sigma_B^2 +
            sigma_w^2)`` from the ``F`` pivot (the lower end is 0 when
            ``F`` is below its upper quantile).
        repeatability: Interval for ``sigma_e^2`` when a separate repeated
            study was given, otherwise ``None``.
        part: Interval for the part-to-part variance inside batches
            (``sigma_w^2 - sigma_e^2``) when a repeated study was given,
            otherwise ``None``.
        repeatability_bound: Without a repeated study, the interval of the
            only thing the layout says about ``sigma_e^2``, that it lies in
            ``[0, sigma_w^2]``: the upper end of ``within`` is its upper
            confidence bound.
        identifiable: ``False`` for the repeatability when no repeated study
            was given.
        notes: Warnings that belong next to the intervals.

    References:
        [EQ-MEAS-MSA-031], [EQ-MEAS-MSA-032].

    """

    study: DestructiveGaugeStudy
    level: float
    within: ComponentInterval
    batch: ComponentInterval
    total: ComponentInterval
    batch_share: ComponentInterval
    repeatability: ComponentInterval | None
    part: ComponentInterval | None
    repeatability_bound: tuple[float, float]
    identifiable: bool
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-031")
@_equation("EQ-MEAS-MSA-032")
@_source(
    "REF-SATTERTHWAITE-1946",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The JSTOR article text was unavailable. The original formula and its "
        "applicability to this destructive design and its variance contrasts "
        "could not be checked."
    ),
)
@_scientific_method(
    "uncertis.destructive_gauge_intervals",
    operation="measurement.quality_control.destructive_component_intervals",
)
def destructive_gauge_intervals(
    y: Sequence[Sequence[float]] | DestructiveGaugeStudy,
    *,
    level: float = 0.95,
    repeatability_ms: float | None = None,
    repeatability_dof: float | None = None,
) -> DestructiveIntervals:
    """Return intervals for a destructive gauge study.

    The within-batch mean square estimates ``sigma_w^2``, the sum of the
    part-to-part variation inside a batch and the repeatability, whatever
    their split, so ``sigma_e^2`` is not identified: it lies between 0 and
    ``sigma_w^2`` and the gauge share of the total variance is bounded, not
    estimated. A separate study that measures a stable reference repeatedly
    (``repeatability_ms`` on ``repeatability_dof`` degrees of freedom, a
    mean square independent of the destructive readings) identifies it, and
    then ``sigma_P(B)^2 = sigma_w^2 - sigma_e^2`` and the batch component
    receive Satterthwaite intervals on three mean squares.

    Args:
        y: ``y[i][j]`` as for :func:`destructive_gauge_study`, or the study.
        level: Coverage probability.
        repeatability_ms: Optional repeatability mean square of a separate
            repeated study.
        repeatability_dof: Its degrees of freedom; both or neither.

    Returns:
        The intervals; ``identifiable`` states whether the repeatability is.

    Raises:
        ValueError: If only one of the two repeatability arguments is given,
            or any input is invalid.

    Equation:
        [EQ-MEAS-MSA-031], [EQ-MEAS-MSA-032].

    References:
        [REF-SATTERTHWAITE-1946] (not read; derived here).

    """
    p = _level(level)
    if (repeatability_ms is None) != (repeatability_dof is None):
        raise ValueError("give repeatability_ms and repeatability_dof together")
    study = y if isinstance(y, DestructiveGaugeStudy) else destructive_gauge_study(y)
    n = study.parts_per_batch
    ms_b, ms_w = study.mean_squares["B"], study.mean_squares["W"]
    nu_b, nu_w = (float(study.degrees_of_freedom[k]) for k in ("B", "W"))
    within = satterthwaite_interval([ms_w], [nu_w], [1.0], level=p, name="within")
    batch = satterthwaite_interval(
        [ms_b, ms_w], [nu_b, nu_w], [1.0 / n, -1.0 / n], level=p, name="batch"
    )
    total = satterthwaite_interval(
        [ms_b, ms_w],
        [nu_b, nu_w],
        [1.0 / n, 1.0 - 1.0 / n],
        level=p,
        name="total",
    )
    f_stat = ms_b / ms_w
    f_dist = FisherF(nu_b, nu_w)
    f_hi = float(f_dist.quantile(0.5 + p / 2.0))
    f_lo = float(f_dist.quantile(0.5 - p / 2.0))
    lam_lo = max(0.0, (f_stat / f_hi - 1.0) / n)
    lam_hi = max(0.0, (f_stat / f_lo - 1.0) / n)
    lam = max(0.0, (f_stat - 1.0) / n)
    share = ComponentInterval(
        "batch share",
        lam / (1.0 + lam),
        lam_lo / (1.0 + lam_lo),
        lam_hi / (1.0 + lam_hi),
        p,
        "exact F pivot",
    )
    notes = []
    if repeatability_ms is None or repeatability_dof is None:
        rep = part = None
        identifiable = False
        notes.append(
            "the repeatability and the part-to-part variance inside a batch "
            "are not separately identified: only their sum is; the gauge "
            "share of the total variance is bounded, not estimated"
        )
    else:
        ms_r = require_finite_real(repeatability_ms, name="repeatability_ms")
        nu_r = require_finite_real(repeatability_dof, name="repeatability_dof")
        rep = satterthwaite_interval(
            [ms_r], [nu_r], [1.0], level=p, name="repeatability"
        )
        part = satterthwaite_interval(
            [ms_b, ms_w, ms_r],
            [nu_b, nu_w, nu_r],
            [0.0, 1.0, -1.0],
            level=p,
            name="part",
        )
        identifiable = True
        if ms_r > ms_w:
            notes.append(
                "the separate repeatability exceeds the within-batch mean "
                "square: the part-to-part estimate is negative"
            )
    return DestructiveIntervals(
        study,
        p,
        within,
        batch,
        total,
        share,
        rep,
        part,
        (0.0, within.upper),
        identifiable,
        tuple(notes),
    )
