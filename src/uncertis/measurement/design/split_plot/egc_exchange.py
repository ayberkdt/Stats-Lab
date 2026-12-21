"""Exchange search for the E, G and c criteria of a split-plot design.

The E, G and c criteria of :mod:`uncertis.measurement.design.split_plot.egc_criteria`
are functions of the generalized-least-squares information
``M(eta) = X' V^-1 X`` of a split-plot design at a known whole-plot variance
ratio ``eta`` [EQ-MEAS-DOE-110]. That module only evaluates them. Two searches
are added here.

* A coordinate exchange that improves one of the three criteria from random
  starts [EQ-MEAS-DOE-130]. It visits the same coordinates as the D-criterion
  exchange of :mod:`uncertis.measurement.design.split_plot.d_optimal` (a hard-to-change
  coordinate is set in every run of its whole plot, an easy-to-change
  coordinate in one run) but compares **criterion values only**: no gradient,
  no derivative of an eigenvalue and no subgradient of a maximum is used, so
  the points where eigenvalues of ``M`` tie (E) or where the largest
  prediction variance moves from one candidate point to another (G) are no
  obstacle. A move is accepted only when it improves the criterion by more
  than an absolute ``1e-12``, so a design is never worse than its start. A
  design whose information is singular (smallest eigenvalue at most ``1e-10``
  times the largest) has no finite G or c value here; it is ranked below every
  nonsingular design, and among singular designs by the number of eigenvalues
  above that threshold and then by the sum of their logarithms, which lets a
  singular start move towards full rank. In particular a design whose
  information is singular is never returned as c-optimal even when ``c' beta``
  is estimable from it (``c'`` in the range of ``M``); such designs are
  excluded, as in :func:`uncertis.measurement.design.split_plot_c_criterion`.
* A maximum of the prediction variance ``f(x)' M^-1 f(x)`` over a continuous
  region, a box or a ball, by a multistart compass search [EQ-MEAS-DOE-131].
  Every start is a feasible point and the search keeps feasibility, so the
  value reported is attained at the reported point: it is a lower bound of
  the true supremum, never an upper bound. A dense grid is the independent
  check of the tests, and it too can only bound the supremum from below.

What is derived here: the acceptance rule of the exchange (value comparison
with the singular ranking), the compass search with projection onto the
region, and the statement that both report attained values. What is classical
and was not read: the E, G and c criteria, coordinate exchange as a
heuristic, and compass (pattern) search for smooth functions. The
Kiefer-Wolfowitz equivalence of the D and G criteria holds for approximate
(continuous) designs, was not read and is mentioned only as context: it is
neither used nor checked here, and it does not apply to the exact split-plot
designs searched here.

What the tests check (``tests/test_design_split_plot_exchange_criteria.py``):
the reported value of the returned design against a dense ``n x n``
covariance route at ratio zero and at positive ratios; a design never worse
than its start; the best of the restarts against the enumeration of every
design of a small case; the continuous maximum against a dense grid on three
designs, on an asymmetric box and against a polar grid on balls, a singular
design that Cholesky factorizes, and the singularity threshold; refusals and
determinism by seed.

Assumptions:
    The whole-plot and run errors are independent normal with a known
    variance ratio; the model terms are the intercept, the main effects and,
    on request, the two-factor products and squares. The exchange searches
    exact designs with a given number of runs per whole plot over candidate
    levels; it is a local search of a discrete problem.

Common pitfalls:
    - Coordinate exchange does not prove optimality. Only an enumeration on a
      small case does; the best of several starts is returned.
    - The G value of the exchange is the maximum over the candidate region
      points supplied; the continuous maximum is a separate routine. It is
      guaranteed to be at least the value at the centre and the vertices of a
      box with at most 8 factors, which are among its starts; for other
      region points, for a ball and for more factors, being at least the grid
      value is an empirical property of the multistart, not a guarantee.
    - The c criterion needs a contrast with one entry per model term, in the
      order of :func:`uncertis.measurement.design.split_plot_model_matrix`.
    - A singular start is ranked by rank and then by the logarithm of the
      nonzero eigenvalues; if no coordinate move makes the information
      nonsingular the returned value is ``inf`` (G, c) or about zero (E).
    - Nonsingular means ``lambda_min > 1e-10 lambda_max``; a design with a
      smaller ratio is treated as singular by the search.

References:
    [REF-JONES-NACHTSHEIM-2009], [EQ-MEAS-DOE-110], [EQ-MEAS-DOE-130],
    [EQ-MEAS-DOE-131].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import count_at_least as _positive_int
from uncertis.measurement.design.split_plot._shared import tuple_matrix as _tuple_matrix
from uncertis.measurement.design.split_plot.ai_criteria import (
    _check_model,
    _check_ratio,
)
from uncertis.measurement.design.split_plot.d_optimal import (
    Plots,
    _check_plots,
    split_plot_information,
    split_plot_model_matrix,
)
from uncertis.measurement.design.split_plot.egc_criteria import region_grid
from uncertis.numerics.linalg import inverse_spd, solve_spd, symmetric_eigen

__all__ = [
    "SplitPlotEGCResult",
    "SplitPlotGMaximum",
    "split_plot_egc_exchange",
    "split_plot_egc_improve",
    "split_plot_g_maximum",
]

_MIN_GAIN = 1e-12
_SINGULAR = 1e-10
_CRITERIA = ("e", "g", "c")

Score = tuple[int, float, float]


@_equation("EQ-MEAS-DOE-130")
def _is_singular(values: Sequence[float]) -> bool:
    """Say whether an information with these eigenvalues counts as singular.

    Args:
        values: Eigenvalues of the information matrix.

    Returns:
        ``True`` when the largest is not positive or the smallest is at most
        ``1e-10`` times the largest. This one rule decides singularity for
        the exchange and for the continuous maximum.

    References:
        [EQ-MEAS-DOE-130]. No mathematical equation is evaluated.

    """
    top = max(values)
    return top <= 0.0 or min(values) <= _SINGULAR * top


@_equation("EQ-MEAS-DOE-110")
def _quadratic_form(inv: Sequence[Sequence[float]], row: Sequence[float]) -> float:
    """Return ``row' inv row``.

    Args:
        inv: Symmetric matrix.
        row: Vector of the same size.

    Returns:
        The quadratic form.

    References:
        [EQ-MEAS-DOE-110], the prediction variance ``f(x)' M^-1 f(x)``.

    """
    total = 0.0
    for a, ra in enumerate(row):
        inv_a = inv[a]
        inner = 0.0
        for b, rb in enumerate(row):
            inner += inv_a[b] * rb
        total += ra * inner
    return total


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-130")
def _make_score(
    criterion: str,
    ratio: float,
    model: str,
    contrast: tuple[float, ...] | None,
    rows: Sequence[Sequence[float]],
) -> Callable[[Plots], Score]:
    """Build the function that scores a design, larger being better.

    The information is called nonsingular when its smallest eigenvalue exceeds
    ``1e-10`` times its largest. The score is ``(level, value, natural)`` and
    only the first two entries are compared, lexicographically. A nonsingular
    design has ``level = p`` (the number of model terms) and ``value`` equal
    to ``lambda_min`` (E), ``-max_x f(x)' M^-1 f(x)`` (G) or
    ``-c' M^-1 c`` (c). A singular design has ``level`` equal to the number
    of eigenvalues above the threshold, below ``p``, and ``value`` equal to
    the sum of their logarithms, so that an exchange can leave a singular
    start. ``natural`` is the reported criterion.

    Args:
        criterion: ``"e"``, ``"g"`` or ``"c"``.
        ratio: Variance ratio.
        model: Model terms.
        contrast: The vector ``c`` for the c criterion, else ``None``.
        rows: Model rows of the region points for the G criterion.

    Returns:
        A function of the whole plots.

    References:
        [EQ-MEAS-DOE-130]. The criteria of [EQ-MEAS-DOE-110] are evaluated.

    """

    def score(plots: Plots) -> Score:
        """Return the score of one design.

        Args:
            plots: Whole plots of runs.

        Returns:
            The triple ``(level, value, natural)``.

        References:
            [EQ-MEAS-DOE-110]. The criterion is evaluated.

        """
        info = _tuple_matrix(split_plot_information(plots, ratio, model))
        values, _ = symmetric_eigen(info)
        p = len(values)
        top = max(values)
        floor = _SINGULAR * top
        smallest = max(0.0, min(values))
        if _is_singular(values):
            kept = [v for v in values if v > floor]
            natural = smallest if criterion == "e" else math.inf
            return (len(kept), math.fsum(math.log(v) for v in kept), natural)
        if criterion == "e":
            return (p, smallest, smallest)
        if criterion == "c":
            assert contrast is not None
            solved = solve_spd(info, contrast)
            var = math.fsum(a * b for a, b in zip(contrast, solved, strict=True))
            return (p, -var, var)
        inv = inverse_spd(info)
        top_var = max(_quadratic_form(inv, row) for row in rows)
        return (p, -top_var, top_var)

    return score


@_equation("EQ-MEAS-DOE-130")
def _improves(new: Score, best: Score) -> bool:
    """Say whether a score is better than the best one by the minimum gain.

    Args:
        new: Candidate score.
        best: Current best score.

    Returns:
        ``True`` when the candidate has a higher level, or the same level and
        a value larger by more than ``1e-12``.

    References:
        [EQ-MEAS-DOE-130]. No mathematical equation is evaluated.

    """
    if new[0] != best[0]:
        return new[0] > best[0]
    return new[1] > best[1] + _MIN_GAIN


@dataclass(frozen=True)
class SplitPlotEGCResult:
    """The best design found by exchange for an E, G or c criterion.

    Args:
        plots: The design, whole plots of runs of factor levels; the first
            ``n_hard`` factors are constant within a whole plot.
        criterion: ``"e"``, ``"g"`` or ``"c"``.
        value: The criterion of the design: ``lambda_min`` (larger is better)
            for E, the largest prediction variance over the region points (G)
            or the variance of ``c' beta_hat`` (c), both in units of
            ``sigma^2`` and smaller being better; ``inf`` for a singular
            information in G and c.
        starts: Number of starts.
        start_values: The criterion of every start before its sweeps.
        final_values: The criterion of every start after its sweeps.
        evaluations: Number of criterion evaluations.
        n_hard: Number of hard-to-change factors.
        ratio: Variance ratio used.
        model: Model terms.
        contrast: The contrast of the c criterion, else ``None``.
        n_region_points: Number of region points of the G criterion, else 0.
        truncated_starts: Number of starts that stopped because ``max_passes``
            sweeps were used while a sweep still moved a coordinate (0 means
            every start reached a fixed point).

    References:
        [EQ-MEAS-DOE-130], [REF-JONES-NACHTSHEIM-2009].

    """

    plots: tuple[tuple[tuple[float, ...], ...], ...]
    criterion: str
    value: float
    starts: int
    start_values: tuple[float, ...]
    final_values: tuple[float, ...]
    evaluations: int
    n_hard: int
    ratio: float
    model: str
    contrast: tuple[float, ...] | None
    n_region_points: int
    truncated_starts: int


@_equation("EQ-MEAS-DOE-130")
def _prepare(
    criterion: str,
    ratio: float,
    model: str,
    n_factors: int,
    contrast: Sequence[float] | None,
    region: Sequence[Sequence[float]] | None,
    region_levels: Sequence[float],
) -> tuple[
    float, tuple[float, ...] | None, list[list[float]], Callable[[Plots], Score]
]:
    """Validate the criterion inputs and build the scoring function.

    Args:
        criterion: ``"e"``, ``"g"`` or ``"c"``.
        ratio: Variance ratio.
        model: Model terms.
        n_factors: Number of factors.
        contrast: Contrast of the c criterion (required for ``"c"``).
        region: Region points of the G criterion, or ``None`` for the grid.
        region_levels: Grid levels used when ``region`` is ``None``.

    Returns:
        The checked ratio, the checked contrast (``None`` unless c), the model
        rows of the region points (empty unless G) and the scoring function.

    Raises:
        ValueError: If the criterion, ratio, model, contrast or region is
            invalid.

    References:
        [EQ-MEAS-DOE-130]. No mathematical equation is evaluated.

    """
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}")
    _check_model(model)
    eta = _check_ratio(ratio, "ratio")
    p = len(split_plot_model_matrix([[0.0] * n_factors], model)[0])
    checked: tuple[float, ...] | None = None
    if criterion == "c":
        if contrast is None:
            raise ValueError("the c criterion needs a contrast")
        checked = tuple(require_finite_real(x, name="contrast entry") for x in contrast)
        if len(checked) != p:
            raise ValueError(f"contrast needs {p} entries, got {len(checked)}")
        if all(x == 0.0 for x in checked):
            raise ValueError("contrast must not be zero")
    elif contrast is not None:
        raise ValueError("a contrast is only used by the c criterion")
    if criterion != "g" and region is not None:
        raise ValueError("a region is only used by the G criterion")
    rows: list[list[float]] = []
    if criterion == "g":
        points = (
            region_grid(n_factors, region_levels)
            if region is None
            else [tuple(pt) for pt in region]
        )
        if not points:
            raise ValueError("the region must contain at least one point")
        for pt in points:
            if len(pt) != n_factors:
                raise ValueError(f"every region point needs {n_factors} levels")
            for x in pt:
                require_finite_real(x, name="region level")
        rows = split_plot_model_matrix(points, model)
    return eta, checked, rows, _make_score(criterion, eta, model, checked, rows)


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-130")
def _exchange_once(
    plots: list[list[list[float]]],
    n_hard: int,
    levels: Sequence[float],
    score: Callable[[Plots], Score],
    max_passes: int,
) -> tuple[Score, int, bool]:
    """Run coordinate exchange on a design to a fixed point.

    The design is changed in place. Every hard-to-change coordinate of a whole
    plot (set in all its runs) and every easy-to-change coordinate of a run is
    visited in a fixed order and moved to the candidate level with the best
    score when that improves it; only scores are compared.

    Args:
        plots: The design, modified in place.
        n_hard: Number of hard-to-change factors.
        levels: Candidate levels.
        score: Scoring function of :func:`_make_score`.
        max_passes: Largest number of sweeps.

    Returns:
        The final score, the number of evaluations and whether the search
        stopped because ``max_passes`` sweeps were used while the last sweep
        still moved a coordinate.

    References:
        [EQ-MEAS-DOE-130]. The criteria of [EQ-MEAS-DOE-110] are evaluated.

    """
    q = len(plots[0][0])
    best = score(plots)
    evaluations = 1
    for _ in range(max_passes):
        changed = False
        for plot in plots:
            for factor in range(n_hard):
                current = plot[0][factor]
                chosen = current
                for level in levels:
                    if level == current:
                        continue
                    for run in plot:
                        run[factor] = level
                    value = score(plots)
                    evaluations += 1
                    if _improves(value, best):
                        best, chosen = value, level
                for run in plot:
                    run[factor] = chosen
                changed = changed or chosen != current
            for run in plot:
                for factor in range(n_hard, q):
                    current = run[factor]
                    chosen = current
                    for level in levels:
                        if level == current:
                            continue
                        run[factor] = level
                        value = score(plots)
                        evaluations += 1
                        if _improves(value, best):
                            best, chosen = value, level
                    run[factor] = chosen
                    changed = changed or chosen != current
        if not changed:
            return best, evaluations, False
    return best, evaluations, True


@_equation("EQ-MEAS-DOE-130")
def _check_levels(levels: Sequence[float]) -> list[float]:
    """Validate the candidate levels.

    Args:
        levels: Candidate levels.

    Returns:
        The levels as floats.

    Raises:
        ValueError: If a level is not finite or fewer than two are distinct.

    References:
        [EQ-MEAS-DOE-130]. No mathematical equation is evaluated.

    """
    grid = [require_finite_real(x, name="level") for x in levels]
    if len(set(grid)) < 2:
        raise ValueError("need at least two distinct candidate levels")
    return grid


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-130")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Optimal Split-Plot Designs, pp. 351-352",
    review="locator_checked",
    relation="background",
    note=(
        "Describes split-plot restriction and coordinate exchange for "
        "D-optimality. E/G/c objectives and the actual branches and sweep logic "
        "are additional."
    ),
)
@_scientific_method(
    "uncertis.split_plot_egc_exchange",
    operation="measurement.design.split_plot_optimal_design",
)
def split_plot_egc_exchange(
    plot_sizes: Sequence[int],
    n_hard: int,
    n_easy: int,
    ratio: float,
    criterion: str,
    *,
    contrast: Sequence[float] | None = None,
    region: Sequence[Sequence[float]] | None = None,
    region_levels: Sequence[float] = (-1.0, 0.0, 1.0),
    model: str = "interactions",
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
    starts: int = 10,
    max_passes: int = 50,
    seed: int | RandomStream | None = None,
) -> SplitPlotEGCResult:
    """Search an E-, G- or c-optimal split-plot design by coordinate exchange.

    Each start draws every hard-to-change setting once per whole plot and
    every easy-to-change setting once per run from ``levels``, then sweeps the
    coordinates as :func:`uncertis.measurement.design.split_plot_coordinate_exchange`
    does, comparing only the values of the chosen criterion, until a sweep
    changes nothing [EQ-MEAS-DOE-130]. The design with the best criterion over
    the starts is returned. The sweeps use no gradient: ties of eigenvalues
    (E) and a moving maximum (G) are handled by comparison alone.

    Args:
        plot_sizes: Number of runs of each whole plot.
        n_hard: Number of hard-to-change factors (the leading columns).
        n_easy: Number of easy-to-change factors.
        ratio: Known variance ratio ``eta >= 0``.
        criterion: ``"e"`` (maximize ``lambda_min(M)``), ``"g"`` (minimize the
            largest prediction variance over the region points) or ``"c"``
            (minimize ``c' M^-1 c``).
        contrast: The vector ``c`` of the c criterion, one entry per model
            term; required for ``"c"`` and refused otherwise.
        region: Region points of the G criterion, each with one level per
            factor; ``None`` uses the grid ``region_levels^q``.
        region_levels: Grid levels used when ``region`` is ``None``.
        model: Model terms, see
            :func:`uncertis.measurement.design.split_plot_model_matrix`.
        levels: Candidate levels of every factor, at least two distinct.
        starts: Number of random starts, at least one.
        max_passes: Largest number of sweeps per start.
        seed: Integer seed, stream, or ``None`` for fresh entropy.

    Returns:
        The best design and the search record.

    Raises:
        ValueError: If a size, count, level list, criterion, ratio, model,
            contrast or region is invalid.

    References:
        [EQ-MEAS-DOE-130], [EQ-MEAS-DOE-110], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    if len(plot_sizes) == 0:
        raise ValueError("need at least one whole plot")
    for size in plot_sizes:
        _positive_int(size, "plot_sizes entry")
    for name, count in (("n_hard", n_hard), ("n_easy", n_easy)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if n_hard + n_easy < 1:
        raise ValueError("need at least one factor")
    _positive_int(starts, "starts")
    _positive_int(max_passes, "max_passes")
    grid = _check_levels(levels)
    eta, checked, rows, score = _prepare(
        criterion, ratio, model, n_hard + n_easy, contrast, region, region_levels
    )
    rng = resolve_stream(seed).generator()
    best_plots: list[list[list[float]]] | None = None
    best_score: Score = (-1, -math.inf, math.inf)
    first: list[float] = []
    last: list[float] = []
    total = 0
    truncated = 0
    for _ in range(starts):
        plots: list[list[list[float]]] = []
        for size in plot_sizes:
            hard = [rng.choice(grid) for _ in range(n_hard)]
            plots.append(
                [
                    [*hard, *(rng.choice(grid) for _ in range(n_easy))]
                    for _ in range(size)
                ]
            )
        first.append(score(plots)[2])
        value, count, cut = _exchange_once(plots, n_hard, grid, score, max_passes)
        total += count
        truncated += int(cut)
        last.append(value[2])
        if best_plots is None or _improves(value, best_score):
            best_plots = [[run[:] for run in p] for p in plots]
            best_score = value
    assert best_plots is not None
    return SplitPlotEGCResult(
        plots=tuple(tuple(tuple(run) for run in plot) for plot in best_plots),
        criterion=criterion,
        value=best_score[2],
        starts=starts,
        start_values=tuple(first),
        final_values=tuple(last),
        evaluations=total,
        n_hard=n_hard,
        ratio=eta,
        model=model,
        contrast=checked,
        n_region_points=len(rows),
        truncated_starts=truncated,
    )


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-130")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Optimal Split-Plot Designs, pp. 351-352",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the coordinate-exchange context for split-plot optimization. The "
        "warm-start single-design E/G/c search is a separate implementation."
    ),
)
@_scientific_method(
    "uncertis.split_plot_egc_improve",
    operation="measurement.design.coordinate_exchange",
)
def split_plot_egc_improve(
    plots: Plots,
    n_hard: int,
    ratio: float,
    criterion: str,
    *,
    contrast: Sequence[float] | None = None,
    region: Sequence[Sequence[float]] | None = None,
    region_levels: Sequence[float] = (-1.0, 0.0, 1.0),
    model: str = "interactions",
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
    max_passes: int = 50,
) -> SplitPlotEGCResult:
    """Improve a given split-plot design by coordinate exchange.

    The same sweeps as :func:`split_plot_egc_exchange`, from the design
    supplied instead of random starts. Only strict improvements are accepted,
    so the returned design is never worse than the one given.

    Args:
        plots: The starting design; the first ``n_hard`` factors must be
            constant within every whole plot.
        n_hard: Number of hard-to-change factors.
        ratio: Known variance ratio ``eta >= 0``.
        criterion: ``"e"``, ``"g"`` or ``"c"``.
        contrast: The vector ``c`` of the c criterion.
        region: Region points of the G criterion, or ``None`` for the grid.
        region_levels: Grid levels used when ``region`` is ``None``.
        model: Model terms.
        levels: Candidate levels, at least two distinct.
        max_passes: Largest number of sweeps.

    Returns:
        The improved design; ``start_values`` and ``final_values`` hold the
        criterion before and after.

    Raises:
        ValueError: If the layout, the counts or any other input is invalid,
            or a hard-to-change factor varies within a whole plot.

    References:
        [EQ-MEAS-DOE-130], [EQ-MEAS-DOE-110], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    q = _check_plots(plots)
    if isinstance(n_hard, bool) or not isinstance(n_hard, int) or not 0 <= n_hard <= q:
        raise ValueError("n_hard must be an integer between 0 and the factor count")
    for plot in plots:
        for run in plot:
            if any(run[f] != plot[0][f] for f in range(n_hard)):
                raise ValueError("a hard-to-change factor varies within a whole plot")
    _positive_int(max_passes, "max_passes")
    grid = _check_levels(levels)
    eta, checked, rows, score = _prepare(
        criterion, ratio, model, q, contrast, region, region_levels
    )
    work = [[list(run) for run in plot] for plot in plots]
    before = score(work)[2]
    value, count, cut = _exchange_once(work, n_hard, grid, score, max_passes)
    after = value[2]
    return SplitPlotEGCResult(
        plots=tuple(tuple(tuple(run) for run in plot) for plot in work),
        criterion=criterion,
        value=after,
        starts=1,
        start_values=(before,),
        final_values=(after,),
        evaluations=count,
        n_hard=n_hard,
        ratio=eta,
        model=model,
        contrast=checked,
        n_region_points=len(rows),
        truncated_starts=int(cut),
    )


# ----------------------------------------------------------------------
# Continuous region for the G criterion
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class SplitPlotGMaximum:
    """The largest prediction variance of a design over a continuous region.

    Args:
        value: The largest value found of ``f(x)' M^-1 f(x)``, in units of
            ``sigma^2``; it is attained at ``point``, so it is a lower bound
            of the supremum over the region (``inf`` for a singular
            information).
        point: The point of the region that attains it.
        region: ``"box"`` or ``"ball"``.
        starts: Number of starts of the local search (random starts plus the
            deterministic ones).
        start_values: The local maximum reached from every start.
        evaluations: Number of evaluations of the prediction variance.
        truncated_starts: Number of starts stopped by ``max_evaluations``
            before the step fell below the tolerance.

    References:
        [EQ-MEAS-DOE-131], [REF-JONES-NACHTSHEIM-2009].

    """

    value: float
    point: tuple[float, ...]
    region: str
    starts: int
    start_values: tuple[float, ...]
    evaluations: int
    truncated_starts: int


@_equation("EQ-MEAS-DOE-131")
def _project(
    point: list[float],
    lower: Sequence[float],
    upper: Sequence[float],
    radius: float | None,
) -> list[float]:
    """Project a point onto the box or the ball.

    Args:
        point: Point to project.
        lower: Lower bounds of the box (ignored for a ball).
        upper: Upper bounds of the box (ignored for a ball).
        radius: Radius of the ball centred at the origin, or ``None`` for the
            box.

    Returns:
        The nearest point of the region (the clipped point for the box, the
        radially scaled point for the ball).

    References:
        [EQ-MEAS-DOE-131]. No mathematical equation is evaluated.

    """
    if radius is None:
        return [
            min(max(x, lo), hi) for x, lo, hi in zip(point, lower, upper, strict=True)
        ]
    norm = math.sqrt(math.fsum(x * x for x in point))
    if norm <= radius:
        return point
    return [x * radius / norm for x in point]


@_equation("EQ-MEAS-DOE-110")
@_equation("EQ-MEAS-DOE-131")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Split-Plot Designs for Response Surface Experiments, Eq. (8), p. 349",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the prediction variance at each point. The global or multistart "
        "maximization over box and ball constraints is outside the paper."
    ),
)
@_scientific_method(
    "uncertis.split_plot_g_maximum",
    operation="measurement.design.split_plot_prediction_criterion",
)
def split_plot_g_maximum(
    plots: Plots,
    ratio: float,
    model: str = "interactions",
    *,
    bounds: Sequence[tuple[float, float]] | None = None,
    radius: float | None = None,
    starts: int = 20,
    tolerance: float = 1e-10,
    max_evaluations: int = 200_000,
    seed: int | RandomStream | None = None,
) -> SplitPlotGMaximum:
    """Return the largest prediction variance over a box or a ball.

    The prediction variance ``v(x) = f(x)' M^-1 f(x)`` of
    [EQ-MEAS-DOE-110] is maximized over the box ``prod [lo_i, hi_i]`` (the
    default is ``[-1, 1]^q``) or the ball ``|x| <= radius`` centred at the
    origin by a compass search from several starts [EQ-MEAS-DOE-131]: the
    ``2q`` coordinate moves of the current step are tried, projected onto the
    region; the best strictly improving one is taken, otherwise the step is
    halved, until it falls below ``tolerance`` times the size of the region.
    The starts are ``starts`` uniform random points, and, for a box with at
    most 8 factors, its centre and its ``2^q`` vertices; each start is the
    initial point of a search and the best result is returned. The result is
    attained at its point, so it never exceeds the supremum; it can fall short
    of it if every start is attracted to a lower local maximum, which only a
    comparison with a dense grid makes unlikely.

    Args:
        plots: Whole plots, see :func:`split_plot_information`.
        ratio: Known variance ratio ``eta >= 0``.
        model: Model terms.
        bounds: ``(lo, hi)`` per factor with ``lo < hi`` for a box; ``None``
            gives ``[-1, 1]`` for every factor. Not allowed with ``radius``.
        radius: Positive radius of the ball centred at the origin.
        starts: Number of random starts, at least one.
        tolerance: Final step relative to the half-width of the region.
        max_evaluations: Largest number of evaluations per start.
        seed: Integer seed, stream, or ``None`` for fresh entropy.

    Returns:
        The maximum, its point and the search record.

    Raises:
        ValueError: If the layout, ratio, model, region or a count is invalid.

    References:
        [EQ-MEAS-DOE-131], [EQ-MEAS-DOE-110], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    q = _check_plots(plots)
    eta = _check_ratio(ratio, "ratio")
    _positive_int(starts, "starts")
    _positive_int(max_evaluations, "max_evaluations")
    tol = require_finite_real(tolerance, name="tolerance")
    if tol <= 0.0:
        raise ValueError("tolerance must be positive")
    if radius is not None and bounds is not None:
        raise ValueError("give bounds or radius, not both")
    lower = [-1.0] * q
    upper = [1.0] * q
    ball: float | None = None
    if radius is not None:
        ball = require_finite_real(radius, name="radius")
        if ball <= 0.0:
            raise ValueError("radius must be positive")
        lower, upper = [-ball] * q, [ball] * q
    elif bounds is not None:
        if len(bounds) != q:
            raise ValueError(f"bounds needs {q} pairs")
        lower = [require_finite_real(b[0], name="lower bound") for b in bounds]
        upper = [require_finite_real(b[1], name="upper bound") for b in bounds]
        if any(lo >= hi for lo, hi in zip(lower, upper, strict=True)):
            raise ValueError("every lower bound must be below its upper bound")
    info = _tuple_matrix(split_plot_information(plots, eta, model))
    values, _ = symmetric_eigen(info)
    if _is_singular(values):
        return SplitPlotGMaximum(
            math.inf, tuple([0.0] * q), "ball" if ball else "box", 0, (), 0, 0
        )
    inv = inverse_spd(info)
    count = [0]

    def variance(x: Sequence[float]) -> float:
        """Return the prediction variance at one point.

        Args:
            x: A point with one level per factor.

        Returns:
            ``f(x)' M^-1 f(x)``.

        References:
            [EQ-MEAS-DOE-110]. The prediction variance is evaluated.

        """
        count[0] += 1
        return _quadratic_form(inv, split_plot_model_matrix([x], model)[0])

    rng = resolve_stream(seed).generator()
    half = [(hi - lo) / 2.0 for lo, hi in zip(lower, upper, strict=True)]
    scale = max(half)
    begin: list[list[float]] = []
    if ball is None and q <= 8:
        mid = [(lo + hi) / 2.0 for lo, hi in zip(lower, upper, strict=True)]
        begin.append(mid)
        for corner in range(2**q):
            begin.append(
                [upper[i] if (corner >> i) & 1 else lower[i] for i in range(q)]
            )
    for _ in range(starts):
        if ball is None:
            begin.append(
                [rng.uniform(lo, hi) for lo, hi in zip(lower, upper, strict=True)]
            )
        else:
            direction = [rng.gauss(0.0, 1.0) for _ in range(q)]
            norm = math.sqrt(math.fsum(d * d for d in direction)) or 1.0
            reach = ball * rng.random() ** (1.0 / q)
            begin.append([d * reach / norm for d in direction])
    best_value = -math.inf
    best_point: list[float] = begin[0]
    reached: list[float] = []
    cut_short = 0
    for start in begin:
        point = _project(list(start), lower, upper, ball)
        current = variance(point)
        step = 0.5 * scale
        used = 0
        while step > tol * scale and used < max_evaluations:
            best_trial: list[float] | None = None
            best_trial_value = current
            for i in range(q):
                for sign in (-1.0, 1.0):
                    trial = list(point)
                    trial[i] += sign * step
                    trial = _project(trial, lower, upper, ball)
                    value = variance(trial)
                    used += 1
                    if value > best_trial_value:
                        best_trial, best_trial_value = trial, value
            if best_trial is None:
                step /= 2.0
            else:
                point, current = best_trial, best_trial_value
        cut_short += int(step > tol * scale)
        reached.append(current)
        if current > best_value:
            best_value, best_point = current, point
    return SplitPlotGMaximum(
        value=best_value,
        point=tuple(best_point),
        region="ball" if ball is not None else "box",
        starts=len(begin),
        start_values=tuple(reached),
        evaluations=count[0],
        truncated_starts=cut_short,
    )
