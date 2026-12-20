"""Explanatory plots for uncertainty-quantification workflows.

The functions take plain numbers (or library result objects through thin
adapters) so they never decide mathematical truth; they only present it under
the shared theme rules.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.validation import coerce_finite_sample, require_finite_real
from uncertis.stats.descriptive import quantile
from uncertis.visualization._layout import halo, keep_inside_axes
from uncertis.visualization.theme import (
    ANNOTATION_SIZE,
    BAND_ALPHA,
    ENTITY_STYLES,
    FITTED,
    INNER_BAND_ALPHA,
    METHOD_NAMES,
    PROJECTED,
    active_palette,
    axis_labels,
    axis_title,
    band,
    direct_labels,
    entity_colour,
    entity_style,
    line,
    new_axes,
    points,
    reference_line,
    themed,
    title_block,
)


@_source("REF-MATPLOTLIB", where=None, relation="background")
def _plain_log_axis(axis: Any, *, percent: bool = False) -> None:
    """Label a logarithmic axis with plain numbers instead of powers of ten.

    Args:
        axis: Matplotlib ``xaxis`` or ``yaxis``.
        percent: Write probabilities as percentages.

    References:
        [REF-MATPLOTLIB]. No equation is evaluated.

    """
    from matplotlib.ticker import FuncFormatter, NullFormatter

    if percent:
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100.0 * v:.4g}%"))
    else:
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


@themed
@_source("REF-MATPLOTLIB", where=None, relation="background")
@_source("REF-MELCHERS-BECK-2018", where="Chapter 3", relation="background")
def plot_method_comparison(
    entries: Sequence[tuple[str, float, float | None, float | None]],
    *,
    reference: float | None = None,
    reference_label: str = "reference",
    log_scale: bool = False,
    quantity_label: str = "Estimate",
    title: str | None = None,
    subtitle: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Compare point estimates with interval whiskers as a dot plot.

    Bars are avoided because a bar's length implies a quantity measured from
    zero; an estimate with an interval is a point with uncertainty.

    Args:
        entries: ``(label, estimate, lower, upper)``; bounds may be ``None``.
        reference: Optional exact or reference value drawn in the accent.
        reference_label: Label for the reference line.
        log_scale: Use a logarithmic value axis (all values must be positive).
        quantity_label: Value-axis title.
        title: Assertion title; a neutral default is used when omitted.
        subtitle: Optional subtitle naming the marks.
        ax: Optional axes.

    Returns:
        Populated axes.

    Raises:
        ValueError: If ``entries`` is empty or a value is not finite.

    References:
        [REF-MATPLOTLIB], [REF-MELCHERS-BECK-2018, Chapter 3].

    """
    if not entries:
        raise ValueError("entries must not be empty")
    axes = new_axes(ax, figsize=(7.2, 0.62 * len(entries) + 1.9))
    palette = active_palette()
    positions = tuple(range(len(entries)))[::-1]
    for position, (label, estimate, lower, upper) in zip(
        positions, entries, strict=True
    ):
        value = require_finite_real(estimate, name=f"{label} estimate")
        if lower is not None and upper is not None:
            axes.hlines(
                position,
                require_finite_real(lower, name=f"{label} lower"),
                require_finite_real(upper, name=f"{label} upper"),
                color=palette.observed,
                linewidth=2.2,
                alpha=0.55,
                zorder=2,
            )
        axes.scatter(
            [value],
            [position],
            s=52.0,
            color=palette.observed,
            edgecolors=palette.canvas,
            linewidths=1.3,
            zorder=4,
        )
        anchor = upper if upper is not None else value
        axes.annotate(
            f"{value:.4g}",
            (anchor, position),
            xytext=(8.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=ANNOTATION_SIZE,
            color=palette.ink,
            path_effects=halo(),
            zorder=6,
        )
    axes.set(yticks=positions, yticklabels=tuple(entry[0] for entry in entries))
    axes.set_ylim(-0.7, len(entries) - 0.2)
    if log_scale:
        axes.set_xscale("log")
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", visible=True, color=palette.rule, linewidth=0.7)
    if reference is not None:
        reference_line(
            axes,
            x=reference,
            label=reference_label,
            entity=reference_label if reference_label in ENTITY_STYLES else None,
        )
    axis_labels(axes, quantity_label)
    title_block(
        axes,
        title or "Method estimates with their uncertainty",
        subtitle or "Dot: estimate. Whisker: reported interval",
    )
    return axes


@themed
@_equation("EQ-SENS-FIRST-001")
@_equation("EQ-SENS-TOTAL-001")
@_source("REF-MATPLOTLIB", where=None, relation="background")
@_source(
    "REF-SALTELLI-2010",
    where="Section 2, Eq. (4)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
def plot_sobol_indices(
    names: Sequence[str],
    first_order: Sequence[float],
    total_effect: Sequence[float],
    *,
    title: str | None = None,
    subtitle: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Draw first-order and total Sobol indices as a sorted dumbbell chart.

    The segment between the two dots is the share of output variance that an
    input causes only through interactions with other inputs.

    Args:
        names: Input names.
        first_order: First-order indices ``S_i``.
        total_effect: Total-effect indices ``S_Ti``.
        title: Assertion title; derived from the data when omitted.
        subtitle: Optional subtitle.
        ax: Optional axes.

    Returns:
        Populated axes.

    Raises:
        ValueError: If the sequences differ in length or are empty.

    Equation:
        [EQ-SENS-FIRST-001], [EQ-SENS-TOTAL-001].

    References:
        [REF-SALTELLI-2010, Section 2, Eq. (4)], [REF-MATPLOTLIB].

    """
    if not names or not len(names) == len(first_order) == len(total_effect):
        raise ValueError("names and indices must be non-empty and equally long")
    order = sorted(range(len(names)), key=lambda index: total_effect[index])
    axes = new_axes(ax, figsize=(7.2, 0.62 * len(names) + 2.0))
    palette = active_palette()
    first_colour = entity_colour("first-order index")
    total_colour = entity_colour("total-effect index")
    for position, index in enumerate(order):
        s1, st = first_order[index], total_effect[index]
        axes.hlines(
            position,
            min(s1, st),
            max(s1, st),
            color=palette.rule,
            linewidth=5.0,
            zorder=1,
        )
        points(axes, [s1], [position], entity="first-order index", size=60.0, zorder=3)
        points(axes, [st], [position], entity="total-effect index", size=60.0, zorder=3)
        axes.annotate(
            f"{st:.2f}",
            (st, position),
            xytext=(9.0, 0.0),
            textcoords="offset points",
            va="center",
            fontsize=ANNOTATION_SIZE,
            color=palette.ink,
        )
    top = len(order) - 1
    top_first, top_total = first_order[order[top]], total_effect[order[top]]
    left_first = top_first <= top_total
    axes.annotate(
        "first-order S_i",
        (min(top_first, top_total) if left_first else max(top_first, top_total), top),
        xytext=(-6.0 if left_first else 6.0, 12.0),
        textcoords="offset points",
        ha="right" if left_first else "left",
        fontsize=ANNOTATION_SIZE,
        fontweight="bold",
        color=first_colour,
    )
    axes.annotate(
        "total S_Ti",
        (max(top_first, top_total) if left_first else min(top_first, top_total), top),
        xytext=(6.0 if left_first else -6.0, 12.0),
        textcoords="offset points",
        ha="left" if left_first else "right",
        fontsize=ANNOTATION_SIZE,
        fontweight="bold",
        color=total_colour,
    )
    axes.set(
        yticks=tuple(range(len(order))), yticklabels=tuple(names[i] for i in order)
    )
    axes.set_ylim(-0.6, len(order) - 0.1)
    # Every Sobol figure of the set shares the 0-1 share scale (ADR-0098), so
    # the same index has the same length in every figure.
    axes.set_xlim(min(0.0, min(first_order)) - 0.03, 1.15)
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", visible=True, color=palette.rule, linewidth=0.7)
    axis_labels(axes, axis_title("variance_share"))
    gaps = [total_effect[i] - first_order[i] for i in range(len(names))]
    candidates = [i for i in range(len(names)) if total_effect[i] > 0.05]
    if title is None and candidates:
        key = max(candidates, key=lambda i: gaps[i] / total_effect[i])
        share = gaps[key] / total_effect[key]
        top_input = max(range(len(names)), key=lambda i: total_effect[i])
        if share >= 0.8:
            title = (
                f"{names[key]} matters only through interactions "
                f"(S = {first_order[key]:.2f}, S_T = {total_effect[key]:.2f})"
            )
        elif gaps[key] < 0.02:
            title = (
                f"{names[top_input]} drives {total_effect[top_input]:.0%} of the "
                "variance; interactions are negligible"
            )
        else:
            title = f"Interactions add {gaps[key]:.2f} to the influence of {names[key]}"
    top_input = max(range(len(names)), key=lambda i: total_effect[i])
    title_block(
        axes,
        title or f"{names[top_input]} drives the most output variance",
        subtitle or "Grey segment: variance an input causes only jointly with others",
    )
    return axes


@themed
@_equation("EQ-BAYES-PRED-001")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 2.5",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (sites.stat.columbia.edu). "
        "Earlier locator: Section 3.3."
    ),
)
@_source("REF-MATPLOTLIB", where=None, relation="background")
def plot_calibration_prediction(
    observed_x: Sequence[float],
    observed_y: Sequence[float],
    grid: Sequence[float],
    mean: Sequence[float],
    parameter_band: tuple[Sequence[float], Sequence[float]],
    predictive_band: tuple[Sequence[float], Sequence[float]],
    *,
    calibration_limit: float | None = None,
    x_label: str = "Input x",
    y_label: str = "Response y",
    confidence: float = 0.95,
    title: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Show a calibrated model, its two uncertainty layers, and the data.

    The inner band (parameter uncertainty) and the outer band (future
    observation) share the model hue; the measurements keep the data hue, and
    the calibration-domain boundary is an accent reference beyond which the
    prediction is an extrapolation (drawn as a projected dash).

    Args:
        observed_x: Calibration inputs.
        observed_y: Calibration measurements.
        grid: Prediction inputs (ascending).
        mean: Posterior mean response on ``grid``.
        parameter_band: Lower and upper bounds from parameter uncertainty.
        predictive_band: Lower and upper bounds for a future observation.
        calibration_limit: Largest calibrated input, if extrapolation is shown.
        x_label: Horizontal axis title.
        y_label: Vertical axis title.
        confidence: Nominal band level, used in labels.
        title: Assertion title.
        ax: Optional axes.

    Returns:
        Populated axes.

    Equation:
        [EQ-BAYES-PRED-001].

    References:
        [REF-GELMAN-ETAL-2013, Section 2.5], [REF-MATPLOTLIB].

    """
    axes = new_axes(ax)
    palette = active_palette()
    model_colour = palette.model
    band(
        axes,
        grid,
        predictive_band[0],
        predictive_band[1],
        color=model_colour,
        alpha=BAND_ALPHA,
    )
    band(
        axes,
        grid,
        parameter_band[0],
        parameter_band[1],
        color=model_colour,
        alpha=INNER_BAND_ALPHA,
    )
    if calibration_limit is None:
        line(axes, grid, mean, color=model_colour)
    else:
        inside = [i for i, x in enumerate(grid) if x <= calibration_limit]
        outside = [i for i, x in enumerate(grid) if x >= calibration_limit]
        line(
            axes,
            [grid[i] for i in inside],
            [mean[i] for i in inside],
            color=model_colour,
        )
        line(
            axes,
            [grid[i] for i in outside],
            [mean[i] for i in outside],
            color=model_colour,
            dashes=PROJECTED,
        )
        reference_line(axes, x=calibration_limit, label="calibration data end")
    points(axes, observed_x, observed_y, color=palette.observed, size=40.0)
    axis_labels(axes, x_label, y_label)
    last = len(grid) - 1
    direct_labels(
        axes,
        (
            (
                grid[last],
                predictive_band[1][last],
                f"{confidence:.0%} future observation",
                model_colour,
            ),
            (grid[last], mean[last], "posterior mean", model_colour),
            (
                grid[last],
                parameter_band[0][last],
                f"{confidence:.0%} parameter band",
                model_colour,
            ),
        ),
    )
    title_block(
        axes,
        title or "Prediction uncertainty widens beyond the calibration data",
        "Dots: measurements. Inner band: parameters. "
        "Outer band: adds measurement noise",
    )
    return axes


@themed
@_equation("EQ-PROP-THRESH-001")
@_equation("EQ-STAT-QUANT-001")
@_source("REF-HYNDMAN-FAN-1996", where=None, relation="background")
@_source("REF-MATPLOTLIB", where=None, relation="background")
def plot_output_distribution(
    values: Iterable[float],
    *,
    name: str = "Y",
    unit: str | None = None,
    threshold: float | None = None,
    failure_below: bool = False,
    probabilities: Sequence[float] = (0.05, 0.5, 0.95),
    bins: int | None = None,
    ax: Any | None = None,
) -> Any:
    """Plot a propagated output distribution with quantiles and a threshold.

    Args:
        values: Propagated output sample.
        name: Output name.
        unit: Optional unit.
        threshold: Optional limit; its tail fraction is annotated.
        failure_below: Report ``P(Y < limit)`` instead of ``P(Y > limit)``
            (for margins, where low values are failures).
        probabilities: Quantile levels drawn as muted ticks.
        bins: Histogram bin count (Freedman-Diaconis-like default).
        ax: Optional axes.

    Returns:
        Populated axes.

    Equation:
        [EQ-STAT-QUANT-001], [EQ-PROP-THRESH-001].

    References:
        [REF-HYNDMAN-FAN-1996], [REF-MATPLOTLIB].

    """
    sample = tuple(sorted(coerce_finite_sample(values, name="values")))
    if len(sample) < 2:
        raise ValueError("at least two values are required")
    axes = new_axes(ax)
    palette = active_palette()
    count = bins or max(12, min(60, int(2.0 * len(sample) ** (1.0 / 3.0))))
    axes.hist(
        sample,
        bins=count,
        color=palette.observed,
        alpha=0.85,
        edgecolor=palette.canvas,
        linewidth=0.8,
        density=True,
        zorder=2,
    )
    top = axes.get_ylim()[1]
    quantile_labels = []
    for row, p in enumerate(probabilities):
        q = quantile(sample, p)
        height = top * (0.95 - 0.09 * (row % 3))
        axes.vlines(
            q, 0.0, height, color=palette.ink, linewidth=0.9, alpha=0.55, zorder=3
        )
        label = axes.annotate(
            f"q{p:g} = {q:.3g}",
            (q, height),
            xytext=(0.0, 3.0),
            textcoords="offset points",
            fontsize=ANNOTATION_SIZE,
            color=palette.ink,
            ha="center",
            va="bottom",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": palette.canvas,
                "edgecolor": "none",
                "alpha": 0.9,
            },
            path_effects=halo(),
            zorder=6,
        )
        quantile_labels.append(label)
    axes.set_ylim(0.0, top * 1.12)
    subtitle = f"{len(sample)} propagated samples; ticks mark the stated quantiles"
    headline = (
        f"{name}: median {quantile(sample, 0.5):.3g}, 90% range "
        f"[{quantile(sample, 0.05):.3g}, {quantile(sample, 0.95):.3g}]"
    )
    if threshold is not None:
        limit = require_finite_real(threshold, name="threshold")
        if failure_below:
            fraction = sum(value < limit for value in sample) / len(sample)
            text = f"limit {limit:g}: P(Y < limit) = {fraction:.3g}"
        else:
            fraction = sum(value > limit for value in sample) / len(sample)
            text = f"limit {limit:g}: P(Y > limit) = {fraction:.3g}"
        reference_line(axes, x=limit, label=None)
        # The note goes in the top corner away from the limit line.
        left_edge, right_edge = axes.get_xlim()
        on_left = (limit - left_edge) / (right_edge - left_edge) < 0.5
        axes.annotate(
            text,
            xy=(1.0 if on_left else 0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0.0, -2.0),
            textcoords="offset points",
            ha="right" if on_left else "left",
            va="top",
            fontsize=ANNOTATION_SIZE,
            fontweight="semibold",
            color=palette.accent,
            path_effects=halo(),
            zorder=6,
        )
        # A quantile label that straddles the limit line moves to its side.
        renderer = axes.figure.canvas.get_renderer()
        line_x = axes.transData.transform((limit, 0.0))[0]
        for label in quantile_labels:
            box = label.get_window_extent(renderer)
            if box.x0 < line_x < box.x1:
                label.set_horizontalalignment(
                    "right" if label.xy[0] < limit else "left"
                )
    keep_inside_axes(axes, quantile_labels)
    axis_labels(axes, name, axis_title("density"), x_unit=unit)
    title_block(axes, headline, subtitle)
    return axes


@themed
@_equation("EQ-SAMP-RQMC-001")
@_source("REF-MATPLOTLIB", where=None, relation="background")
@_source("REF-OWEN-2013", where="Section 17.2", relation="background")
def plot_design_comparison(
    summary: Mapping[str, tuple[float, float]],
    *,
    size: int | None = None,
    ax: Any | None = None,
) -> Any:
    """Compare sampling designs by the spread of replicate mean estimates.

    Args:
        summary: ``design -> (mean of means, std of means)`` as returned by
            :func:`uncertis.uq.propagation.compare_designs`.
        size: Points per replicate, used in the subtitle.
        ax: Optional axes.

    Returns:
        Populated axes with a logarithmic error axis.

    Equation:
        [EQ-SAMP-RQMC-001].

    References:
        [REF-OWEN-2013, Section 17.2], [REF-MATPLOTLIB].

    """
    if not summary:
        raise ValueError("summary must not be empty")
    names = {
        "mc": "Monte Carlo",
        "lhs": "Latin hypercube",
        "halton": "Halton (RQMC)",
        "sobol": "Sobol (RQMC)",
    }
    ordered = sorted(summary.items(), key=lambda item: item[1][1], reverse=True)
    axes = new_axes(ax, figsize=(7.2, 0.62 * len(ordered) + 1.9))
    palette = active_palette()
    positions = tuple(range(len(ordered)))[::-1]
    baseline = summary.get("mc", ordered[0][1])[1]
    for position, (design, (_, spread)) in zip(positions, ordered, strict=True):
        colour = palette.muted if design == "mc" else palette.observed
        axes.hlines(
            position, spread, baseline, color=colour, linewidth=1.6, alpha=0.6, zorder=1
        )
        axes.scatter(
            [spread],
            [position],
            s=56.0,
            color=colour,
            edgecolors=palette.canvas,
            linewidths=1.3,
            zorder=3,
        )
        gain = baseline / spread if spread > 0.0 else math.inf
        axes.annotate(
            f"{spread:.3g}" + ("" if design == "mc" else f"  ({gain:.0f}x smaller)"),
            (spread, position),
            xytext=(-9.0, 0.0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=ANNOTATION_SIZE,
            color=palette.ink,
        )
    axes.set_xscale("log")
    _plain_log_axis(axes.xaxis)
    low = min(spread for _, (_, spread) in ordered)
    axes.set_xlim(low / 12.0, baseline * 2.0)
    axes.set(yticks=positions, yticklabels=tuple(names.get(d, d) for d, _ in ordered))
    axes.set_ylim(-0.7, len(ordered) - 0.3)
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", visible=True, color=palette.rule, linewidth=0.7)
    axis_labels(axes, "Standard deviation of the mean estimate")
    best_name, (_, best_spread) = ordered[-1]
    title_block(
        axes,
        f"{names.get(best_name, best_name)} cuts the estimation error "
        f"{baseline / best_spread:.0f}x versus Monte Carlo",
        "Spread of replicate means"
        + ("" if size is None else f" at {size} points each")
        + "; smaller is better",
    )
    return axes


@themed
@_equation("EQ-PROP-THRESH-001")
@_source("REF-MATPLOTLIB", where=None, relation="background")
@_source("REF-SMITH-UQ-2024", where="Chapter 4", relation="background")
def plot_exceedance_curves(
    curves: Mapping[str, Sequence[tuple[float, float]]],
    *,
    threshold: float | None = None,
    x_label: str = "Level y",
    unit: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Plot one or more exceedance curves ``P(Y > y)`` on a log axis.

    Args:
        curves: Label to ``(level, exceedance)`` pairs; the first curve uses
            the data hue, the second the model hue, then further slots.
        threshold: Optional limit drawn in the accent.
        x_label: Level-axis title.
        unit: Optional unit.
        ax: Optional axes.

    Returns:
        Populated axes.

    Equation:
        [EQ-PROP-THRESH-001].

    References:
        [REF-SMITH-UQ-2024, Chapter 4], [REF-MATPLOTLIB].

    """
    if not curves:
        raise ValueError("curves must not be empty")
    axes = new_axes(ax)
    palette = active_palette()
    labels: list[tuple[float, float, str, str]] = []
    floor = 1.0
    for index, (label, pairs) in enumerate(curves.items()):
        colour = palette.series[index % len(palette.series)]
        kept = [(x, p) for x, p in pairs if p > 0.0]
        if not kept:
            continue
        xs, ps = zip(*kept, strict=True)
        floor = min(floor, min(ps))
        axes.step(
            xs,
            ps,
            where="post",
            color=colour,
            linewidth=2.0,
            linestyle="-" if index == 0 else FITTED,
        )
        labels.append((xs[-1], ps[-1], label, colour))
    axes.set_yscale("log")
    _plain_log_axis(axes.yaxis, percent=True)
    axes.set_ylim(floor / 2.0, 1.2)
    if threshold is not None:
        reference_line(axes, x=threshold, label="limit")
    axis_labels(axes, x_label, axis_title("exceedance_probability"), x_unit=unit)
    direct_labels(axes, labels)
    title_block(
        axes,
        "Exceedance probability falls steeply in the tail",
        "Empirical complementary CDF on a logarithmic probability axis",
    )
    return axes


@themed
@_equation("EQ-PROP-THRESH-001")
@_source("REF-MATPLOTLIB", where=None, relation="background")
@_source("REF-ROCKAFELLAR-URYASEV-2002", where=None, relation="background")
def plot_loss_exceedance(
    losses: Sequence[float],
    value_at_risk: Mapping[float, float],
    conditional_value_at_risk: Mapping[float, float],
    *,
    unit: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Plot the loss exceedance curve with VaR and CVaR markers.

    The curve ``P(L > l)`` is drawn on a logarithmic probability axis so tail
    risk stays visible; each VaR level is a muted drop line and each CVaR a
    rimmed marker on the same horizontal level.

    Args:
        losses: Sample of losses (zero losses allowed).
        value_at_risk: Confidence level to VaR.
        conditional_value_at_risk: Confidence level to CVaR.
        unit: Optional loss unit.
        ax: Optional axes.

    Returns:
        Populated axes.

    Equation:
        [EQ-PROP-THRESH-001].

    References:
        [REF-ROCKAFELLAR-URYASEV-2002], [REF-MATPLOTLIB].

    """
    sample = sorted(coerce_finite_sample(losses, name="losses"))
    if not sample:
        raise ValueError("losses must not be empty")
    axes = new_axes(ax)
    palette = active_palette()
    n = len(sample)
    xs = [value for value in sample]
    ps = [(n - index - 1) / n for index in range(n)]
    kept = [(x, p) for x, p in zip(xs, ps, strict=True) if p > 0.0]
    if kept:
        axes.step(
            [x for x, _ in kept],
            [p for _, p in kept],
            where="post",
            color=palette.observed,
            linewidth=2.0,
            zorder=3,
        )
    floor = 1.0 / n
    for level in sorted(value_at_risk):
        tail = 1.0 - level
        var = value_at_risk[level]
        cvar = conditional_value_at_risk.get(level, math.nan)
        axes.hlines(
            tail,
            var,
            cvar if math.isfinite(cvar) else var,
            color=palette.model,
            linewidth=1.4,
            zorder=2,
        )
        points(axes, [var], [tail], color=palette.observed, size=34.0, zorder=5)
        if math.isfinite(cvar):
            points(axes, [cvar], [tail], color=palette.model, size=44.0, zorder=5)
        axes.annotate(
            f"{level:.0%}: VaR {var:.3g} / CVaR {cvar:.3g}",
            (cvar if math.isfinite(cvar) else var, tail),
            xytext=(8.0, 0.0),
            textcoords="offset points",
            va="center",
            fontsize=ANNOTATION_SIZE,
            color=palette.ink,
        )
        floor = min(floor, tail)
    axes.set_yscale("log")
    _plain_log_axis(axes.yaxis, percent=True)
    axes.set_ylim(floor / 3.0, 1.3)
    axes.set_xlim(left=min(0.0, sample[0]))
    axis_labels(axes, "Loss", axis_title("exceedance_probability"), x_unit=unit)
    mean = math.fsum(sample) / n
    title_block(
        axes,
        f"Expected loss {mean:.3g}, but the worst 1% averages "
        f"{conditional_value_at_risk.get(0.99, max(sample)):.3g}",
        "Curve: loss exceedance. Teal dot: VaR. Copper dot: CVaR (mean beyond VaR)",
    )
    return axes


@themed
@_equation("EQ-REL-FORM-001")
@_source("REF-MATPLOTLIB", where=None, relation="background")
@_source("REF-MELCHERS-BECK-2018", where="Chapter 5", relation="background")
def plot_form_geometry(
    function: Any,
    design_point: Sequence[float],
    beta: float,
    *,
    axis_names: tuple[str, str] = ("u1", "u2"),
    samples: Sequence[Sequence[float]] | None = None,
    extent: float | None = None,
    grid: int = 90,
    ax: Any | None = None,
) -> Any:
    """Draw the FORM picture in a two-dimensional standard-normal slice.

    The limit-state curve ``g(u) = 0`` separates safe from failure regions,
    the dashed circle of radius ``beta`` is the set of points as likely as
    the design point, and the design point is where the circle touches the
    curve. Optional samples show which draws failed.

    Args:
        function: Callable ``g(u1, u2)`` on the slice (failure when ``<= 0``).
        design_point: Design point coordinates in the slice.
        beta: Reliability index.
        axis_names: Axis labels for the two standard-normal coordinates.
        samples: Optional standard-normal points to scatter.
        extent: Half-width of the plotted square (defaults to ``beta + 2``).
        grid: Grid resolution for the contour.
        ax: Optional axes.

    Returns:
        Populated axes.

    Equation:
        [EQ-REL-FORM-001].

    References:
        [REF-MELCHERS-BECK-2018, Chapter 5], [REF-MATPLOTLIB].

    """
    axes = new_axes(ax, figsize=(5.8, 5.4))
    palette = active_palette()
    # The same encoding as plot_design_points (ADR-0046, ADR-0098): the exact
    # limit state is a reference over a light failure domain, the design
    # point a model result, failed samples data, the beta circle context.
    reference = entity_colour("limit state")
    half = extent if extent is not None else abs(beta) + 2.0
    ticks = [-half + 2.0 * half * k / (grid - 1) for k in range(grid)]
    values = [[function(x, y) for x in ticks] for y in ticks]
    axes.contourf(
        ticks, ticks, values, levels=[-1e300, 0.0], colors=[reference], alpha=0.08
    )
    axes.contour(
        ticks,
        ticks,
        values,
        levels=[0.0],
        colors=[reference],
        linewidths=entity_style("limit state").width,
    )
    if samples:
        safe = [point for point in samples if function(point[0], point[1]) > 0.0]
        failed = [point for point in samples if function(point[0], point[1]) <= 0.0]
        for chosen, name, size, alpha in (
            (safe, "safe samples", 5.0, 0.35),
            (failed, "failed samples", 7.0, 0.65),
        ):
            if chosen:
                axes.scatter(
                    [p[0] for p in chosen],
                    [p[1] for p in chosen],
                    s=size,
                    color=entity_colour(name),
                    alpha=alpha,
                    edgecolors="none",
                    zorder=2,
                    label=name,
                )
    circle_x = [abs(beta) * math.cos(2.0 * math.pi * k / 200) for k in range(201)]
    circle_y = [abs(beta) * math.sin(2.0 * math.pi * k / 200) for k in range(201)]
    line(axes, circle_x, circle_y, entity="beta circle")
    axes.plot(
        [0.0, design_point[0]],
        [0.0, design_point[1]],
        color=palette.muted,
        linewidth=0.7,
        zorder=3,
    )
    points(
        axes,
        [design_point[0]],
        [design_point[1]],
        entity="design point",
        size=70.0,
        zorder=6,
    )
    axes.plot([0.0], [0.0], marker="+", color=palette.muted, markersize=8, zorder=3)
    # The label sits outward along the radius, off the beta circle.
    radius = math.hypot(design_point[0], design_point[1])
    out_x, out_y = (
        (design_point[0] / radius, design_point[1] / radius)
        if radius > 0.0
        else (0.7071, 0.7071)
    )
    axes.annotate(
        f"design point u*  (beta = {beta:.3f})",
        (design_point[0], design_point[1]),
        xytext=(12.0 * out_x, 12.0 * out_y),
        textcoords="offset points",
        ha="left" if out_x >= 0.0 else "right",
        va="bottom" if out_y >= 0.0 else "top",
        fontsize=ANNOTATION_SIZE,
        fontweight="bold",
        color=entity_colour("design point"),
        path_effects=halo(),
        zorder=7,
    )
    axes.annotate(
        "failure region g <= 0",
        xy=(0.98, 0.04 if design_point[1] < 0 else 0.96),
        xycoords="axes fraction",
        ha="right",
        va="bottom" if design_point[1] < 0 else "top",
        fontsize=ANNOTATION_SIZE,
        color=reference,
        fontweight="semibold",
    )
    axes.set_xlim(-half, half)
    axes.set_ylim(-half, half)
    axes.set_aspect("equal")
    axes.grid(axis="both", color=palette.rule, linewidth=0.6)
    axes.spines["left"].set_visible(True)
    axis_labels(
        axes, f"Standard normal {axis_names[0]}", f"Standard normal {axis_names[1]}"
    )
    title_block(
        axes,
        f"The closest failure point lies beta = {beta:.2f} from the origin",
        "Standard-normal space. Line: g = 0. Dotted circle: equally likely points",
    )
    return axes


@themed
@_source("REF-MATPLOTLIB", where=None, relation="background")
@_source("REF-MELCHERS-BECK-2018", where="Chapters 3-5", relation="background")
def plot_reliability_comparison(
    rows: Sequence[Any],
    *,
    reference: float | None = None,
    reference_label: str = "reference",
    ax: Any | None = None,
) -> Any:
    """Compare reliability methods by failure probability and model cost.

    Method codes are written out with the names of the set contract
    (:data:`uncertis.visualization.theme.METHOD_NAMES`, ADR-0098), so a
    method has one name in every figure.

    Args:
        rows: Objects with ``method``, ``probability``, ``evaluations`` and an
            optional ``coefficient_of_variation`` (for example
            ``reliability.MethodComparison.rows``).
        reference: Optional reference failure probability.
        reference_label: Label for the reference line.
        ax: Optional axes.

    Returns:
        Populated axes with a logarithmic probability axis.

    References:
        [REF-MELCHERS-BECK-2018, Chapters 3-5], [REF-MATPLOTLIB].

    """
    entries: list[tuple[str, float, float | None, float | None]] = []
    for row in rows:
        cov = getattr(row, "coefficient_of_variation", None)
        pf = float(row.probability)
        method = METHOD_NAMES.get(row.method, row.method)
        if cov is not None and math.isfinite(cov) and pf > 0.0:
            spread = 1.96 * cov * pf
            entries.append(
                (
                    f"{method}  ({row.evaluations:,} runs)",
                    pf,
                    max(pf - spread, pf / 50.0),
                    pf + spread,
                )
            )
        else:
            entries.append((f"{method}  ({row.evaluations:,} runs)", pf, None, None))
    magnitudes = [value for entry in entries for value in entry[1:] if value]
    wide = max(magnitudes) / min(magnitudes) > 10.0 if magnitudes else False
    cheapest = min(rows, key=lambda row: row.evaluations)
    costliest = max(rows, key=lambda row: row.evaluations)
    axes = plot_method_comparison(
        entries,
        reference=reference,
        reference_label=reference_label,
        log_scale=wide,
        quantity_label=axis_title("failure_probability"),
        title=f"{METHOD_NAMES.get(cheapest.method, cheapest.method)} needs "
        f"{cheapest.evaluations:,} runs; "
        f"{METHOD_NAMES.get(costliest.method, costliest.method)} needs "
        f"{costliest.evaluations:,}",
        subtitle="Dot: estimate. Whisker: about 95% (1.96 c.o.v.) where reported",
        ax=ax,
    )
    if wide:
        _plain_log_axis(axes.xaxis)
    return axes


@_equation("EQ-STAT-QUANT-001")
@_source(
    "REF-GELMAN-ETAL-2013",
    where="Section 2.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
)
def credible_band(
    samples: Sequence[Sequence[float]], level: float = 0.95
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Return pointwise median and equal-tailed band from sample curves.

    Args:
        samples: Sample curves of equal length (one curve per draw).
        level: Central band probability.

    Returns:
        Lower, median, and upper pointwise curves.

    Equation:
        [EQ-STAT-QUANT-001].

    References:
        [REF-GELMAN-ETAL-2013, Section 2.3].

    """
    columns = tuple(zip(*samples, strict=True))
    tail = 0.5 * (1.0 - level)
    lower = tuple(quantile(column, tail) for column in columns)
    middle = tuple(quantile(column, 0.5) for column in columns)
    upper = tuple(quantile(column, 1.0 - tail) for column in columns)
    return lower, middle, upper


__all__ = [
    "credible_band",
    "plot_calibration_prediction",
    "plot_design_comparison",
    "plot_exceedance_curves",
    "plot_form_geometry",
    "plot_reliability_comparison",
    "plot_loss_exceedance",
    "plot_method_comparison",
    "plot_output_distribution",
    "plot_sobol_indices",
]
