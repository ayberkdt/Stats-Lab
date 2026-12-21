"""E-, G- and c-criteria of split-plot designs and a split-split-plot search.

The D criterion of :mod:`uncertis.measurement.design.split_plot.d_optimal` and the A and
I criteria of :mod:`uncertis.measurement.design.split_plot.ai_criteria` are functions of
the generalized-least-squares information ``M(eta) = X' V^-1 X`` of a split-plot design
at a known whole-plot to sub-plot variance ratio ``eta``. Three more criteria of the
covariance ``sigma^2 M^-1`` of the fixed effects are added here [EQ-MEAS-DOE-110]:

* E: the smallest eigenvalue of ``M`` (larger is better), the inverse of the
  largest variance of a unit-length contrast;
* G: the largest prediction variance ``f(x)' M^-1 f(x)`` over a candidate
  region, scanned point by point (smaller is better);
* c: the variance ``c' M^-1 c`` of a stated linear combination ``c' beta`` of
  the fixed effects (smaller is better).

The definitions are classical and were not read; the split-plot forms follow
by inserting the information of [EQ-MEAS-DOE-080]. At ``eta = 0`` the
information is ``X'X`` and the three criteria equal those of a completely
randomized design with the same runs [EQ-MEAS-DOE-111].

A coordinate exchange over split-split-plot layouts maximizes the D
criterion of [EQ-MEAS-DOE-093]. Whole-plot factors keep one level within a
whole plot, sub-plot factors one level within a sub-plot and run factors vary
from run to run; every sweep moves one coordinate at a time to the candidate
level with the largest criterion [EQ-MEAS-DOE-112]. With one run per sub-plot
the search reaches the ``log det`` of the existing split-plot search at the
ratio ``eta_w / (1 + eta_s)`` less ``p log(1 + eta_s)``, and the same layout
when ``eta_s = 0``.

Assumptions:
    The whole-plot, sub-plot and run errors are independent normal with
    known variance ratios; the model terms are the intercept, the main
    effects and, on request, the two-factor products and squares. The G
    criterion is a maximum over the candidate points given, not over a
    continuous region; a maximum over a box or a ball and an exchange
    search for the E, G and c criteria are in
    :mod:`uncertis.measurement.design.split_plot.egc_exchange`.

Common pitfalls:
    - The E criterion is the smallest eigenvalue, so it depends on the scale
      of the factors: coding every factor to ``[-1, 1]`` first is what makes
      eigenvalues of different terms comparable.
    - The G value is the maximum over the points supplied. A coarse grid can
      miss the worst point between its nodes; compare two grids before
      trusting the value.
    - Every criterion depends on the variance ratios; a design that is
      optimal at one pair is generally not optimal at another.
    - Coordinate exchange is a local search of a discrete problem; only an
      enumeration on a small case proves the optimum.

References:
    [REF-JONES-NACHTSHEIM-2009], [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111],
    [EQ-MEAS-DOE-112].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import count_at_least as _positive_int
from uncertis.measurement.design.split_plot._shared import tuple_matrix as _tuple_matrix
from uncertis.measurement.design.split_plot.ai_criteria import (
    Plots,
    _check_model,
    _check_ratio,
    split_split_plot_d_criterion,
)
from uncertis.measurement.design.split_plot.d_optimal import (
    split_plot_information,
    split_plot_model_matrix,
)
from uncertis.numerics.linalg import inverse_spd, solve_spd, symmetric_eigen

__all__ = [
    "SplitPlotGResult",
    "SplitSplitPlotExchangeResult",
    "region_grid",
    "split_plot_c_criterion",
    "split_plot_e_criterion",
    "split_plot_g_criterion",
    "split_split_plot_exchange",
]

_MIN_GAIN = 1e-12


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-111")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The article gives determinant and integrated prediction criteria. No "
        "smallest-eigenvalue E-optimality objective was located for the "
        "split-plot model."
    ),
)
@_scientific_method(
    "uncertis.split_plot_e_criterion",
    operation="measurement.design.split_plot_criterion",
)
def split_plot_e_criterion(
    plots: Plots, ratio: float, model: str = "interactions"
) -> float:
    """Return the E criterion, the smallest eigenvalue of the information.

    Args:
        plots: Whole plots; each plot is a sequence of runs and each run a
            sequence of factor levels.
        ratio: Known variance ratio ``eta >= 0``.
        model: ``"main"``, ``"interactions"`` or ``"quadratic"``.

    Returns:
        ``lambda_min(M)`` in units of ``1 / sigma^2`` (larger is better), at
        least zero. A singular information gives a value of the order of the
        rounding error of ``M``, not exactly zero. At ``ratio = 0`` it is
        ``lambda_min(X'X)``, the value of a completely randomized design with
        the same runs [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111].

    Raises:
        ValueError: If the layout, the ratio or the model is invalid.

    References:
        [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111], [REF-JONES-NACHTSHEIM-2009].

    """
    info = split_plot_information(plots, ratio, model)
    values, _ = symmetric_eigen(_tuple_matrix(info))
    return max(0.0, min(values))


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-111")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Split-Plot Designs for Response Surface Experiments, Eqs. (5)-(8), p. 349",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the inverse-information matrix used in prediction variance. "
        "Substitution of a specified coefficient contrast is an implementation "
        "specialization."
    ),
)
@_scientific_method(
    "uncertis.split_plot_c_criterion",
    operation="measurement.design.split_plot_variance_criterion",
)
def split_plot_c_criterion(
    plots: Plots,
    ratio: float,
    contrast: Sequence[float],
    model: str = "interactions",
) -> float:
    """Return the variance of a linear combination of the fixed effects.

    Args:
        plots: Whole plots, see :func:`split_plot_e_criterion`.
        ratio: Known variance ratio ``eta >= 0``.
        contrast: The vector ``c`` with one entry per model term (intercept,
            main effects, two-factor products, squares, in the order of
            :func:`uncertis.measurement.design.split_plot_model_matrix`).
        model: Model terms.

    Returns:
        ``c' M^-1 c`` in units of ``sigma^2`` (smaller is better); ``inf``
        when the information is singular. At ``ratio = 0`` it is
        ``c' (X'X)^-1 c`` [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111].

    Raises:
        ValueError: If the layout, the ratio or the model is invalid, the
            contrast has the wrong length or an entry is not finite, or the
            contrast is zero.

    References:
        [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111], [REF-JONES-NACHTSHEIM-2009].

    """
    info = split_plot_information(plots, ratio, model)
    c = [require_finite_real(x, name="contrast entry") for x in contrast]
    if len(c) != len(info):
        raise ValueError(f"contrast needs {len(info)} entries, got {len(c)}")
    if all(x == 0.0 for x in c):
        raise ValueError("contrast must not be zero")
    try:
        solved = solve_spd(_tuple_matrix(info), tuple(c))
    except ValueError:
        return math.inf
    return math.fsum(a * b for a, b in zip(c, solved, strict=True))


@_equation("EQ-MEAS-DOE-110")
@_scientific_method(
    "uncertis.region_grid", operation="measurement.design.candidate_grid"
)
def region_grid(
    n_factors: int, levels: Sequence[float] = (-1.0, 0.0, 1.0)
) -> list[tuple[float, ...]]:
    """Return every point of the grid ``levels^n_factors``.

    Args:
        n_factors: Number of factors, at least one.
        levels: Candidate levels of every factor, at least one.

    Returns:
        The grid points in lexicographic order of the levels as given.

    Raises:
        ValueError: If ``n_factors`` is invalid or ``levels`` is empty or has
            a value that is not finite.

    References:
        [EQ-MEAS-DOE-110]. No mathematical equation is evaluated.

    """
    q = _positive_int(n_factors, "n_factors")
    grid = [require_finite_real(x, name="level") for x in levels]
    if not grid:
        raise ValueError("need at least one level")
    return list(itertools.product(grid, repeat=q))


@dataclass(frozen=True)
class SplitPlotGResult:
    """The G criterion of a split-plot design and where it is attained.

    Args:
        value: The largest prediction variance ``f(x)' M^-1 f(x)`` over the
            points scanned, in units of ``sigma^2`` (``inf`` for a singular
            information).
        point: The first scanned point that attains the value.
        n_points: Number of points scanned.
        mean_value: The mean prediction variance over the same points.

    References:
        [EQ-MEAS-DOE-110], [REF-JONES-NACHTSHEIM-2009].

    """

    value: float
    point: tuple[float, ...]
    n_points: int
    mean_value: float


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-111")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Split-Plot Designs for Response Surface Experiments, Eq. (8), p. 349",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the pointwise prediction variance integrand. Maximizing that "
        "variance across the design region is a separate criterion."
    ),
)
@_scientific_method(
    "uncertis.split_plot_g_criterion",
    operation="measurement.design.split_plot_prediction_criterion",
)
def split_plot_g_criterion(
    plots: Plots,
    ratio: float,
    model: str = "interactions",
    *,
    region: Sequence[Sequence[float]] | None = None,
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
) -> SplitPlotGResult:
    """Return the G criterion, the largest prediction variance on a region.

    The prediction variance of the mean response at ``x`` is
    ``f(x)' M^-1 f(x)`` in units of ``sigma^2``. The information is inverted
    once and every candidate point is scanned [EQ-MEAS-DOE-110].

    Args:
        plots: Whole plots, see :func:`split_plot_e_criterion`.
        ratio: Known variance ratio ``eta >= 0``.
        model: Model terms.
        region: Candidate points, each with one level per factor. When
            ``None`` the grid ``levels^q`` of :func:`region_grid` is used.
        levels: Grid levels used when ``region`` is ``None``.

    Returns:
        The maximum, the point that attains it, the number of points and the
        mean over the points.

    Raises:
        ValueError: If the layout, the ratio or the model is invalid or the
            region is empty or its points have the wrong length.

    References:
        [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-111], [REF-JONES-NACHTSHEIM-2009].

    """
    info = split_plot_information(plots, ratio, model)
    q = len(plots[0][0])
    points = region_grid(q, levels) if region is None else [tuple(pt) for pt in region]
    if not points:
        raise ValueError("the region must contain at least one point")
    rows = []
    for pt in points:
        if len(pt) != q:
            raise ValueError(f"every region point needs {q} levels")
        for x in pt:
            require_finite_real(x, name="region level")
        rows.append(split_plot_model_matrix([pt], model)[0])
    try:
        inv = inverse_spd(_tuple_matrix(info))
    except ValueError:
        return SplitPlotGResult(math.inf, points[0], len(points), math.inf)
    p = len(inv)
    variances = [
        math.fsum(row[a] * inv[a][b] * row[b] for a in range(p) for b in range(p))
        for row in rows
    ]
    top = max(variances)
    return SplitPlotGResult(
        value=top,
        point=tuple(points[variances.index(top)]),
        n_points=len(points),
        mean_value=math.fsum(variances) / len(variances),
    )


# ----------------------------------------------------------------------
# Exchange over split-split-plot layouts
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class SplitSplitPlotExchangeResult:
    """The best split-split-plot layout found by coordinate exchange.

    Args:
        layout: Whole plots of sub-plots of runs of factor levels. The
            columns are the whole-plot factors, then the sub-plot factors,
            then the run factors.
        log_det: ``log det`` of the three-stratum information.
        starts: Number of random starts.
        start_log_dets: The ``log det`` reached from each start (``-inf``
            when a start stayed singular).
        evaluations: Number of criterion evaluations.
        n_whole: Number of whole-plot factors.
        n_sub: Number of sub-plot factors.
        n_run: Number of run factors.
        ratio_whole: Whole-plot variance ratio used.
        ratio_sub: Sub-plot variance ratio used.
        model: Model terms.

    References:
        [EQ-MEAS-DOE-112], [REF-JONES-NACHTSHEIM-2009].

    """

    layout: tuple[tuple[tuple[tuple[float, ...], ...], ...], ...]
    log_det: float
    starts: int
    start_log_dets: tuple[float, ...]
    evaluations: int
    n_whole: int
    n_sub: int
    n_run: int
    ratio_whole: float
    ratio_sub: float
    model: str


@_equation("EQ-MEAS-DOE-093")
@_equation("EQ-MEAS-DOE-112")
def _exchange_layout(
    layout: list[list[list[list[float]]]],
    counts: tuple[int, int, int],
    levels: Sequence[float],
    ratios: tuple[float, float],
    model: str,
    max_passes: int,
) -> tuple[float, int]:
    """Run coordinate exchange over a layout to a fixed point.

    The layout is changed in place. A whole-plot coordinate is set in every
    run of its whole plot, a sub-plot coordinate in every run of its sub-plot
    and a run coordinate in one run; each is visited in a fixed order (whole
    plots, then their sub-plots, then their runs) and moved to the candidate
    level with the largest criterion when that improves it by more than an
    absolute ``1e-12``.

    Args:
        layout: The layout, modified in place.
        counts: Numbers of whole-plot, sub-plot and run factors.
        levels: Candidate levels.
        ratios: The whole-plot and sub-plot variance ratios.
        model: Model terms.
        max_passes: Largest number of sweeps.

    Returns:
        The final ``log det`` and the number of evaluations.

    References:
        [EQ-MEAS-DOE-112]. The criterion of [EQ-MEAS-DOE-093] is evaluated.

    """
    n_whole, n_sub, _ = counts
    eta_w, eta_s = ratios

    def score() -> float:
        """Return the D criterion of the current layout.

        Returns:
            ``log det`` of the three-stratum information.

        References:
            [EQ-MEAS-DOE-093]. The criterion is evaluated.

        """
        return split_split_plot_d_criterion(layout, eta_w, eta_s, model)

    def move(
        runs: list[list[float]], columns: Sequence[int], best: float
    ) -> tuple[float, int, bool]:
        """Move each given column of a group of runs to its best level.

        Args:
            runs: The runs that share the coordinate (they are set together).
            columns: Factor columns to visit in order.
            best: Criterion of the current layout.

        Returns:
            The new criterion, the evaluations used and whether anything moved.

        References:
            [EQ-MEAS-DOE-112]. The criterion of [EQ-MEAS-DOE-093] is
            evaluated.

        """
        used = 0
        moved = False
        for col in columns:
            current = runs[0][col]
            chosen = current
            for level in levels:
                if level == current:
                    continue
                for run in runs:
                    run[col] = level
                value = score()
                used += 1
                if value > best + _MIN_GAIN:
                    best, chosen = value, level
            for run in runs:
                run[col] = chosen
            moved = moved or chosen != current
        return best, used, moved

    best = score()
    evaluations = 1
    whole_cols = range(n_whole)
    sub_cols = range(n_whole, n_whole + n_sub)
    run_cols = range(n_whole + n_sub, sum(counts))
    for _ in range(max_passes):
        changed = False
        for plot in layout:
            flat = [run for sub in plot for run in sub]
            best, used, moved = move(flat, whole_cols, best)
            evaluations += used
            changed = changed or moved
            for sub in plot:
                best, used, moved = move(sub, sub_cols, best)
                evaluations += used
                changed = changed or moved
                for run in sub:
                    best, used, moved = move([run], run_cols, best)
                    evaluations += used
                    changed = changed or moved
        if not changed:
            break
    return best, evaluations


@_equation("EQ-MEAS-DOE-093")
@_equation("EQ-MEAS-DOE-112")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The coordinate-exchange passage on p. 352 covers two strata. The "
        "three-stratum search is not presented here and the separate 2009 paper "
        "is only cited."
    ),
)
@_scientific_method(
    "uncertis.split_split_plot_exchange",
    operation="measurement.design.coordinate_exchange",
)
def split_split_plot_exchange(
    sizes: Sequence[Sequence[int]],
    n_whole: int,
    n_sub: int,
    n_run: int,
    ratio_whole: float,
    ratio_sub: float,
    *,
    model: str = "interactions",
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
    starts: int = 10,
    max_passes: int = 50,
    seed: int | RandomStream | None = None,
) -> SplitSplitPlotExchangeResult:
    """Search a D-optimal split-split-plot layout by coordinate exchange.

    Each start draws every whole-plot setting once per whole plot, every
    sub-plot setting once per sub-plot and every run setting once per run
    from ``levels``, then sweeps the coordinates, moving each to its best
    candidate level until a sweep changes nothing [EQ-MEAS-DOE-112]. The
    layout with the largest ``log det`` of the information of
    [EQ-MEAS-DOE-093] over the starts is returned. With one run per sub-plot
    the draws and the sweeps are those of
    :func:`uncertis.measurement.design.split_plot_coordinate_exchange` with the sub-plot
    and run factors both easy to change, at ratio
    ``ratio_whole / (1 + ratio_sub)``; the ``log det`` differs from that
    search by ``p log(1 + ratio_sub)`` and the layout is the same when
    ``ratio_sub = 0``.

    Args:
        sizes: For every whole plot, the number of runs of each of its
            sub-plots.
        n_whole: Number of whole-plot factors (the leading columns).
        n_sub: Number of sub-plot factors (the next columns).
        n_run: Number of run factors (the last columns).
        ratio_whole: Known ratio ``eta_w = sigma_w^2 / sigma^2 >= 0``.
        ratio_sub: Known ratio ``eta_s = sigma_s^2 / sigma^2 >= 0``.
        model: Model terms.
        levels: Candidate levels of every factor, at least two distinct.
        starts: Number of random starts, at least one.
        max_passes: Largest number of sweeps per start.
        seed: Integer seed, stream, or ``None`` for fresh entropy.

    Returns:
        The best layout and the search record.

    Raises:
        ValueError: If a size, count, level list, ratio or model is invalid.

    References:
        [EQ-MEAS-DOE-112], [EQ-MEAS-DOE-093], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    if len(sizes) == 0 or any(len(plot) == 0 for plot in sizes):
        raise ValueError("need at least one whole plot and a sub-plot in each")
    for plot_sizes in sizes:
        for size in plot_sizes:
            _positive_int(size, "sizes entry")
    counts = []
    for name, count in (("n_whole", n_whole), ("n_sub", n_sub), ("n_run", n_run)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        counts.append(count)
    if sum(counts) < 1:
        raise ValueError("need at least one factor")
    _positive_int(starts, "starts")
    _positive_int(max_passes, "max_passes")
    grid = [require_finite_real(x, name="level") for x in levels]
    if len(set(grid)) < 2:
        raise ValueError("need at least two distinct candidate levels")
    eta_w = _check_ratio(ratio_whole, "ratio_whole")
    eta_s = _check_ratio(ratio_sub, "ratio_sub")
    rng = resolve_stream(seed).generator()
    best_layout: list[list[list[list[float]]]] | None = None
    best_value = -math.inf
    values: list[float] = []
    total = 0
    for _ in range(starts):
        layout: list[list[list[list[float]]]] = []
        for plot_sizes in sizes:
            whole = [rng.choice(grid) for _ in range(counts[0])]
            plot: list[list[list[float]]] = []
            for size in plot_sizes:
                sub = [rng.choice(grid) for _ in range(counts[1])]
                plot.append(
                    [
                        [*whole, *sub, *(rng.choice(grid) for _ in range(counts[2]))]
                        for _ in range(size)
                    ]
                )
            layout.append(plot)
        value, count = _exchange_layout(
            layout,
            (counts[0], counts[1], counts[2]),
            grid,
            (eta_w, eta_s),
            model,
            max_passes,
        )
        total += count
        values.append(value)
        if best_layout is None or value > best_value:
            best_layout = [[[run[:] for run in sub] for sub in p] for p in layout]
            best_value = value
    assert best_layout is not None
    return SplitSplitPlotExchangeResult(
        layout=tuple(
            tuple(tuple(tuple(run) for run in sub) for sub in plot)
            for plot in best_layout
        ),
        log_det=best_value,
        starts=starts,
        start_log_dets=tuple(values),
        evaluations=total,
        n_whole=counts[0],
        n_sub=counts[1],
        n_run=counts[2],
        ratio_whole=eta_w,
        ratio_sub=eta_s,
        model=model,
    )
