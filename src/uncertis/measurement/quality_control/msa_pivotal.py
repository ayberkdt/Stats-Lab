"""Generalized pivotal intervals for gauge components and gauge ratios.

Work package 06 asks for intervals of the single variance components of a
balanced crossed gauge study (``sigma_P^2``, ``sigma_O^2``, ``sigma_PO^2``,
which are differences of mean squares) and of the gauge ratios. The modified
large-sample interval for a combination with negative coefficients is a
published construction whose formula was not read, so it is not implemented
here. This module builds intervals from generalized pivotal quantities
instead.

What is derived here. In the balanced crossed random-effects model the four
mean squares ``MS_i`` are independent and ``nu_i MS_i / EMS_i`` has a
chi-square law with ``nu_i`` degrees of freedom [EQ-MEAS-MSA-080]. The pivot
``R_i = nu_i ms_i / W_i`` (``ms_i`` observed, ``W_i`` an independent
chi-square draw) is a function of the observed ``ms_i`` and of ``W_i`` whose
distribution given the data does not depend on unknown parameters, and it
equals ``EMS_i`` when ``W_i`` takes its realized value
``nu_i MS_i / EMS_i``. A parameter that is a function of the expected mean
squares is replaced by the same function of the pivots, and the interval is
formed by the percentiles of that pivot over seeded draws. Components, the
gauge variance and the ratios ``GRR / total``, ``sigma_P^2 / GRR`` and
``sigma_P^2 / total`` are functions of the same four pivots
[EQ-MEAS-MSA-081]. With one term and a positive coefficient the pivot is the
exact chi-square pivot, so the interval is the exact chi-square interval up
to the Monte Carlo error of the percentile.

What is classical and was not read. The generalized pivotal quantity
concept, the independence and chi-square laws of the balanced mean squares
(also assumed by :func:`uncertis.measurement.crossed_mls_intervals`) and
the method-of-moments components are classical constructions that this run
did not read. The chi-square laws are assumed by both the code and the
quadrature oracle of the tests and are checked independently only by
simulating whole gauge studies from raw data. Published generalized
confidence intervals for gauge studies (for example in
[REF-BURDICK-BORROR-MONTGOMERY-2005]) were not read; the intervals here, in
particular the truncation of the component pivots at zero inside the gauge
variance and the ratios, are this package's construction, and no equivalence
with any published interval was checked or is claimed.

What is not provided. The modified large-sample interval implemented in
:func:`uncertis.measurement.mls_interval` takes non-negative coefficients
only; the published modified large-sample intervals for combinations with
negative coefficients were not read and are not implemented. No claim of
exact coverage is made for the components or the ratios: a generalized pivot
interval has no coverage guarantee in general, and the simulated coverage is
reported next to the intervals in the tests and the notes.

Negative pivot draws. A component pivot can be negative (``MS_O`` below
``MS_PO`` for the operator, for example). For a single component the
percentile ends are those of the untruncated pivot and both ends are cut at
zero afterwards, since the parameter is non-negative; the cut does not
change whether a positive parameter value is covered, and for a parameter
equal to zero it can only add coverage (an interval with both ends negative
becomes ``[0, 0]``). For the gauge variance and the ratios the component
pivots are truncated at zero before they are combined, the rule that
:func:`uncertis.measurement.crossed_gauge_study` applies to the estimates,
and this changes the pivot and so can change the coverage (the simulated
coverage of the gauge variance with a small operator variance was lower with
the truncation than without it, with every miss at the lower end, see
[EQ-MEAS-MSA-082]). ``negative_fraction`` counts what the interval says: for
a single component or a combination the draws with a negative pivot; for the
gauge variance and the ratios the draws in which any component pivot that
enters was truncated before combining. A note about a cut is added only when
an end is actually at zero; a note about truncation is added when that
fraction exceeds half the tail probability.

Monte Carlo error. Every end is a percentile of ``draws`` seeded draws. The
Monte Carlo standard error of an end is estimated from 20 consecutive batches
of draws as ``sd / sqrt(20)`` of the batch percentiles (a rough value from
20 numbers). It does not include the sampling variability of the data. It is
measured to be within about 7 per cent of the standard deviation over seeds
at 20000 draws and 15 to 18 per cent low at 1000 draws for a difference of
mean squares, and a note is added when a batch has fewer than 10 draws beyond
an end. The value of an end cut at zero is ``None``.

What the tests check. The one-term interval equals the exact chi-square
interval within four Monte Carlo standard errors; the pivot of a difference
of two mean squares and the operator, part and interaction ends of the
crossed study have the distribution function given by a numerical quadrature
of the chi-square law at the percentiles within the sampling error of the
draws; the gauge variance equals the combination of the same draws when no
truncation is active and lies above it when truncation is active; the Monte
Carlo error has the scale of the order-statistic standard error; the
non-negative combinations are compared with
:func:`uncertis.measurement.mls_interval` as a measured table, not as an
equality; whole gauge studies are simulated and the coverage of every
interval is reported with its standard error; and one seed reproduces the
result field by field.

References:
    [EQ-MEAS-MSA-080], [EQ-MEAS-MSA-081], [EQ-MEAS-MSA-082],
    [REF-SEARLE-CASELLA-MCCULLOCH-1992] (named, not read).

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import (
    RandomStream,
    require_finite_real,
    resolve_stream,
)
from uncertis.core._scalar import sorted_quantile as _percentile
from uncertis.measurement.quality_control.msa import (
    CrossedGaugeStudy,
    crossed_gauge_study,
)
from uncertis.measurement.quality_control.msa_intervals import _level

__all__ = [
    "CrossedPivotalIntervals",
    "PivotalInterval",
    "crossed_pivotal_intervals",
    "pivotal_combination_interval",
]

_BATCHES = 20
_METHOD = "generalized pivotal quantity (derived here)"
_MIN_DRAWS = 1000


@dataclass(frozen=True)
class PivotalInterval:
    """A generalized pivotal interval with its Monte Carlo error.

    Attributes:
        name: Name of the quantity.
        estimate: Point estimate of the quantity.
        lower: Lower end, the ``(1 - level) / 2`` percentile of the pivot.
        upper: Upper end, the ``(1 + level) / 2`` percentile of the pivot.
        level: Nominal coverage probability.
        method: Name of the construction, always stated.
        draws: Number of pivot draws behind the ends.
        lower_mcse: Monte Carlo standard error of the lower end, ``None``
            when the end was cut at zero (whether the percentile falls below
            zero is itself a Monte Carlo outcome, so no certainty is implied).
        upper_mcse: As ``lower_mcse`` for the upper end.
        negative_fraction: For a single component or a combination, the
            fraction of draws in which the pivot was negative; for the gauge
            variance and the ratios, the fraction of draws in which any
            component pivot that enters was truncated at zero before
            combining.
        notes: Warnings that belong next to the interval.

    References:
        [EQ-MEAS-MSA-080], [EQ-MEAS-MSA-081].

    """

    name: str
    estimate: float
    lower: float
    upper: float
    level: float
    method: str
    draws: int
    lower_mcse: float | None
    upper_mcse: float | None
    negative_fraction: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CrossedPivotalIntervals:
    """Generalized pivotal intervals for a balanced crossed gauge study.

    Attributes:
        study: The ANOVA fit the intervals belong to.
        level: Nominal coverage probability.
        draws: Number of pivot draws.
        intervals: Intervals keyed by quantity: ``"repeatability"``,
            ``"interaction"``, ``"operator"``, ``"part"``,
            ``"grr_variance"``, ``"grr_over_total"``, ``"part_over_grr"``
            and ``"part_over_total"``.
        notes: Warnings that belong next to the intervals.

    References:
        [EQ-MEAS-MSA-081].

    """

    study: CrossedGaugeStudy
    level: float
    draws: int
    intervals: dict[str, PivotalInterval]
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-080")
def _check_draws(draws: int) -> int:
    """Validate the number of pivot draws.

    Args:
        draws: Requested number of draws.

    Returns:
        ``draws`` unchanged.

    Raises:
        ValueError: If ``draws`` is not an integer of at least 1000.

    References:
        [EQ-MEAS-MSA-080]. No mathematical equation is evaluated.

    """
    if isinstance(draws, bool) or not isinstance(draws, int):
        raise ValueError("draws must be an integer")
    if draws < _MIN_DRAWS:
        raise ValueError(f"at least {_MIN_DRAWS} draws are required")
    return draws


@_equation("EQ-MEAS-MSA-080")
def _pivot_draws(
    mean_square: float, dof: float, rng: random.Random, draws: int
) -> list[float]:
    """Draw the pivot ``nu ms / W`` of one expected mean square.

    Args:
        mean_square: Observed mean square.
        dof: Degrees of freedom ``nu``.
        rng: Random generator.
        draws: Number of draws.

    Returns:
        ``draws`` values ``nu ms / W`` with ``W`` a chi-square draw with
        ``nu`` degrees of freedom.

    Raises:
        ValueError: If a chi-square draw underflowed to zero, which happens
            with high probability for degrees of freedom of the order of
            0.01 and below.

    References:
        [EQ-MEAS-MSA-080].

    """
    out = []
    scale = dof * mean_square
    for _ in range(draws):
        w = rng.gammavariate(dof / 2.0, 2.0)
        if not w > 0.0:
            raise ValueError(
                "a chi-square draw underflowed to zero; the degrees of "
                "freedom are too small for the pivot"
            )
        out.append(scale / w)
    return out


@_equation("EQ-MEAS-MSA-080")
def _batch_mcse(values: Sequence[float], probability: float) -> float:
    """Estimate the Monte Carlo standard error of a percentile by batches.

    The draws are cut into 20 consecutive batches of equal size, the
    percentile of each batch is taken and ``sd / sqrt(20)`` of those 20
    numbers is returned. The standard deviation of a batch percentile is
    about ``sqrt(20)`` times that of the percentile of all draws, so the
    quotient estimates the error of the full-sample percentile.

    Args:
        values: Draws in generation order.
        probability: Percentile level in ``(0, 1)``.

    Returns:
        The estimated standard error (itself a rough value from 20 numbers).

    References:
        [EQ-MEAS-MSA-080]. No mathematical equation is evaluated beyond a
        batch-means standard deviation.

    """
    size = len(values) // _BATCHES
    marks = [
        _percentile(sorted(values[b * size : (b + 1) * size]), probability)
        for b in range(_BATCHES)
    ]
    centre = math.fsum(marks) / _BATCHES
    var = math.fsum((m - centre) ** 2 for m in marks) / (_BATCHES - 1)
    return math.sqrt(var / _BATCHES)


@_equation("EQ-MEAS-MSA-080")
def _interval_of(
    values: Sequence[float],
    *,
    name: str,
    estimate: float,
    level: float,
    method: str,
    floor_at_zero: bool,
    negative_fraction: float,
    truncated: bool = False,
) -> PivotalInterval:
    """Form the percentile interval of pivot draws.

    Args:
        values: Pivot draws in generation order.
        name: Name of the quantity.
        estimate: Point estimate.
        level: Coverage probability.
        method: Name of the construction.
        floor_at_zero: Cut both ends at zero.
        negative_fraction: Fraction of draws with a negative pivot, or, when
            ``truncated``, with a truncated component pivot.
        truncated: The draws combine component pivots that were truncated at
            zero (gauge variance and ratios).

    Returns:
        The interval with batch Monte Carlo errors and notes that say only
        what was counted.

    References:
        [EQ-MEAS-MSA-080].

    """
    tail = 0.5 - level / 2.0
    ordered = sorted(values)
    lo = _percentile(ordered, tail)
    up = _percentile(ordered, 1.0 - tail)
    lo_se: float | None = _batch_mcse(values, tail)
    up_se: float | None = _batch_mcse(values, 1.0 - tail)
    notes: list[str] = []
    if floor_at_zero:
        if lo <= 0.0:
            lo, lo_se = 0.0, None
            notes.append(
                f"{negative_fraction:.3f} of the pivot draws were negative, "
                "so the lower end is cut at zero and has no Monte Carlo "
                "standard error"
            )
        if up <= 0.0:
            up, up_se = 0.0, None
            notes.append("the upper end is also cut at zero")
    if truncated:
        if negative_fraction > tail:
            notes.append(
                f"{negative_fraction:.3f} of the draws had a component pivot "
                "truncated at zero before combining; truncation raises each "
                "draw and in the simulations of [EQ-MEAS-MSA-082] lowered the "
                "coverage of the gauge variance by up to about 0.02 when the "
                "operator variance was small, every miss being at the lower end"
            )
        if lo == 0.0:
            notes.append(
                "the lower end is zero because the part pivot was truncated "
                "at zero in more than half the tail probability of the draws"
            )
    if (len(values) // _BATCHES) * tail < 10.0:
        notes.append(
            "fewer than 10 draws per batch lie beyond an end; the Monte "
            "Carlo standard error is rough and tends to be low"
        )
    return PivotalInterval(
        name,
        estimate,
        lo,
        up,
        level,
        method,
        len(values),
        lo_se,
        up_se,
        negative_fraction,
        tuple(notes),
    )


@_equation("EQ-MEAS-MSA-080")
@_scientific_method(
    "uncertis.pivotal_combination_interval",
    operation="stats.inference.combination_interval",
)
def pivotal_combination_interval(
    mean_squares: Sequence[float],
    dof: Sequence[float],
    coefficients: Sequence[float],
    *,
    level: float = 0.95,
    draws: int = 20000,
    seed: int | RandomStream | None = 0,
    name: str = "linear combination",
    floor_at_zero: bool = False,
) -> PivotalInterval:
    """Return the generalized pivotal interval of a linear combination.

    For independent mean squares ``MS_i`` with ``nu_i`` degrees of freedom
    and expectations ``E_i``, the parameter is ``theta = sum c_i E_i`` with
    coefficients of any sign. The pivot is ``sum c_i nu_i ms_i / W_i`` with
    independent chi-square draws ``W_i``; the interval is the pair of
    percentiles ``(1 - level) / 2`` and ``(1 + level) / 2`` of the draws.
    With one positive coefficient this is the exact chi-square interval up
    to the Monte Carlo error of the percentiles. There is no claim of exact
    coverage with more than one term.

    Args:
        mean_squares: Observed mean squares, non-negative.
        dof: Degrees of freedom, positive.
        coefficients: Coefficients ``c_i`` of any sign, not all zero.
        level: Coverage probability in ``(0, 1)``.
        draws: Number of pivot draws, at least 1000.
        seed: Seed or random stream.
        name: Name of the quantity in the result.
        floor_at_zero: Cut both ends at zero, for a quantity known to be
            non-negative.

    Returns:
        The interval labelled ``"generalized pivotal quantity (derived
        here)"``. The point estimate is ``sum c_i ms_i``; the lower end and
        its error are ``None`` when ``floor_at_zero`` cut it.

    Raises:
        ValueError: If the lengths differ, a mean square or degree of
            freedom is invalid, no coefficient is non-zero, ``draws`` or
            ``level`` is invalid, or a chi-square draw underflowed to zero
            (degrees of freedom of the order of 0.01 or below).
        TypeError: If a value is not a real number (booleans included) or
            the seed has an unsupported type.

    Equation:
        [EQ-MEAS-MSA-080].

    References:
        [EQ-MEAS-MSA-080]; the pivot concept is classical and was not read.

    """
    p = _level(level)
    n_draws = _check_draws(draws)
    if not len(mean_squares) == len(dof) == len(coefficients):
        raise ValueError("mean_squares, dof and coefficients must have equal length")
    if len(mean_squares) == 0:
        raise ValueError("at least one mean square is required")
    ms = [require_finite_real(v, name="mean square") for v in mean_squares]
    nu = [require_finite_real(v, name="dof") for v in dof]
    c = [require_finite_real(v, name="coefficient") for v in coefficients]
    if any(v < 0.0 for v in ms):
        raise ValueError("mean squares must be non-negative")
    if any(not v > 0.0 for v in nu):
        raise ValueError("degrees of freedom must be positive")
    if all(v == 0.0 for v in c):
        raise ValueError("at least one coefficient must be non-zero")
    rng: random.Random = resolve_stream(seed).generator()
    per_term = [_pivot_draws(m, v, rng, n_draws) for m, v in zip(ms, nu, strict=True)]
    values = [
        math.fsum(k * col[t] for k, col in zip(c, per_term, strict=True))
        for t in range(n_draws)
    ]
    estimate = math.fsum(k * m for k, m in zip(c, ms, strict=True))
    return _interval_of(
        values,
        name=name,
        estimate=estimate,
        level=p,
        method=_METHOD,
        floor_at_zero=floor_at_zero,
        negative_fraction=sum(v < 0.0 for v in values) / n_draws,
    )


@_equation("EQ-MEAS-MSA-080")
@_equation("EQ-MEAS-MSA-081")
@_scientific_method(
    "uncertis.crossed_pivotal_intervals",
    operation="measurement.quality_control.crossed_gauge_intervals",
)
def crossed_pivotal_intervals(
    y: Sequence[Sequence[Sequence[float]]],
    *,
    level: float = 0.95,
    draws: int = 20000,
    seed: int | RandomStream | None = 0,
) -> CrossedPivotalIntervals:
    """Return generalized pivotal intervals for the crossed gauge study.

    With ``p`` parts, ``o`` operators and ``r`` replicates the components
    are the moment estimators ``sigma_e^2 = MS_E``,
    ``sigma_PO^2 = (MS_PO - MS_E) / r``,
    ``sigma_O^2 = (MS_O - MS_PO) / (p r)`` and
    ``sigma_P^2 = (MS_P - MS_PO) / (o r)``. Each is replaced by the same
    function of the four pivots ``nu_i ms_i / W_i`` (one shared set of
    draws, so that quantities built from the same pivots stay dependent).
    The gauge variance is ``GRR = sigma_e^2 + max(sigma_O^2, 0) +
    max(sigma_PO^2, 0)`` and the ratios are ``GRR / (GRR + max(sigma_P^2,
    0))``, ``max(sigma_P^2, 0) / GRR`` (the variance ratio behind the
    number of distinct categories) and ``max(sigma_P^2, 0) / (GRR +
    max(sigma_P^2, 0))``, with the component pivots truncated at zero as
    the fit truncates the estimates. A monotone function of a ratio, such
    as the number of distinct categories ``1.41 sqrt(ratio)``, has as ends
    the same function of the ends, up to the interpolation between
    neighbouring order statistics.

    Args:
        y: ``y[i][j][k]`` for part, operator and replicate; balanced.
        level: Coverage probability in ``(0, 1)``.
        draws: Number of pivot draws, at least 1000.
        seed: Seed or random stream.

    Returns:
        The intervals with the fit. The single components have both ends
        cut at zero (a cut end has ``None`` as its error); the point
        estimates of the single components are the unconstrained moment
        estimators, those of the gauge variance and the ratios use
        components truncated at zero.

    Raises:
        ValueError: If the array is invalid (see
            :func:`uncertis.measurement.crossed_gauge_study`), the
            repeatability mean square is zero, an option is invalid, or a
            chi-square draw underflowed to zero.
        TypeError: If ``level`` is not a real number (booleans included) or
            the seed has an unsupported type.

    Equation:
        [EQ-MEAS-MSA-081].

    References:
        [EQ-MEAS-MSA-080], [EQ-MEAS-MSA-081]; the pivot concept is
        classical and was not read.

    """
    p_level = _level(level)
    n_draws = _check_draws(draws)
    study = crossed_gauge_study(y)
    p, o, r = study.parts, study.operators, study.replicates
    ms, df = study.mean_squares, study.degrees_of_freedom
    if not ms["E"] > 0.0:
        raise ValueError("the repeatability mean square is zero")
    rng: random.Random = resolve_stream(seed).generator()
    piv = {k: _pivot_draws(ms[k], df[k], rng, n_draws) for k in ("E", "PO", "O", "P")}
    cols: dict[str, list[float]] = {
        k: [] for k in ("e", "po", "op", "pt", "grr", "gt", "pg", "pt_total")
    }
    anyneg_grr = anyneg_all = 0
    for t in range(n_draws):
        re, rpo, ro, rp = piv["E"][t], piv["PO"][t], piv["O"][t], piv["P"][t]
        po = (rpo - re) / r
        op = (ro - rpo) / (p * r)
        pt = (rp - rpo) / (o * r)
        grr = re + max(op, 0.0) + max(po, 0.0)
        part = max(pt, 0.0)
        cols["e"].append(re)
        cols["po"].append(po)
        cols["op"].append(op)
        cols["pt"].append(pt)
        cols["grr"].append(grr)
        cols["gt"].append(grr / (grr + part))
        cols["pg"].append(part / grr)
        cols["pt_total"].append(part / (grr + part))
        anyneg_grr += op < 0.0 or po < 0.0
        anyneg_all += op < 0.0 or po < 0.0 or pt < 0.0
    comp = study.components
    grr_hat, part_hat = study.grr_variance, study.part_variance
    neg = {
        "interaction": sum(v < 0.0 for v in cols["po"]) / n_draws,
        "operator": sum(v < 0.0 for v in cols["op"]) / n_draws,
        "part": sum(v < 0.0 for v in cols["pt"]) / n_draws,
    }
    spec = (
        ("repeatability", "e", comp["repeatability"], True, 0.0),
        ("interaction", "po", comp["interaction"], True, neg["interaction"]),
        ("operator", "op", comp["operator"], True, neg["operator"]),
        ("part", "pt", comp["part"], True, neg["part"]),
        ("grr_variance", "grr", grr_hat, False, anyneg_grr / n_draws),
        ("grr_over_total", "gt", grr_hat / (grr_hat + part_hat), False,
         anyneg_all / n_draws),
        ("part_over_grr", "pg", part_hat / grr_hat, False, anyneg_all / n_draws),
        ("part_over_total", "pt_total", part_hat / (grr_hat + part_hat), False,
         anyneg_all / n_draws),
    )  # fmt: skip
    out = {
        key: _interval_of(
            cols[col],
            name=key,
            estimate=est,
            level=p_level,
            method=_METHOD,
            floor_at_zero=floor,
            negative_fraction=frac,
            truncated=not floor,
        )
        for key, col, est, floor, frac in spec
    }
    notes = [
        "generalized pivotal intervals have no coverage guarantee for the "
        "single components or the ratios; the simulated coverage can fall "
        "below the nominal level (the gauge variance with a small operator "
        "variance in the simulations of EQ-MEAS-MSA-082)",
        "component pivots are truncated at zero inside the gauge variance and "
        "the ratios, as the fit truncates its estimates; the ends of a single "
        "component are cut at zero afterwards",
        f"Monte Carlo draws: {n_draws}; the standard error of each end is in "
        "the interval",
    ]
    if study.negative_components:
        notes.append(f"raw negative estimates: {', '.join(study.negative_components)}")
    return CrossedPivotalIntervals(study, p_level, n_draws, out, tuple(notes))
