"""D-optimal split-plot designs by coordinate exchange.

A split-plot experiment runs ``b`` whole plots; the hard-to-change factors keep
one level within a whole plot and the easy-to-change factors vary from run to
run. With a random whole-plot effect of variance ``sigma_w^2`` and run errors
of variance ``sigma^2``, the variance ratio ``eta = sigma_w^2 / sigma^2`` is
taken as known and the generalized-least-squares information of the model
terms is ``X' V^-1 X / sigma^2`` with ``V = I + eta Z Z'``. Because ``V`` is
block diagonal the inverse has the closed form of the Woodbury identity, so
the information needs only the model matrix and the column sums of each whole
plot [EQ-MEAS-DOE-080].

The D criterion is the log-determinant of that information; at ``eta = 0`` it
is the criterion of a completely randomized design [EQ-MEAS-DOE-081]. A
coordinate exchange over candidate levels, changing one hard-to-change setting
of a whole plot or one easy-to-change setting of a run at a time, searches
for the optimal design from random starts [EQ-MEAS-DOE-082].

Assumptions:
    The whole-plot and run errors are independent normal with a known
    variance ratio; the model terms are the intercept, the main effects and,
    on request, the two-factor interactions and squares. Every whole plot
    carries the hard-to-change factors at one setting.

Common pitfalls:
    - The variance ratio is an input. A design that is optimal at one ratio
      is generally not optimal at another; the exchange is local to the
      ratio it is given.
    - Coordinate exchange finds a local optimum of a discrete problem. The
      best of several random starts is returned; nothing proves it is the
      global optimum except an enumeration, which is only possible on small
      cases.
    - Singular starts have a log-determinant of minus infinity; a run size
      smaller than the number of model terms never leaves it.

References:
    [REF-JONES-NACHTSHEIM-2009], [EQ-MEAS-DOE-080], [EQ-MEAS-DOE-081],
    [EQ-MEAS-DOE-082].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.numerics.linalg import log_det_spd

__all__ = [
    "SplitPlotExchangeResult",
    "split_plot_coordinate_exchange",
    "split_plot_d_criterion",
    "split_plot_information",
    "split_plot_model_matrix",
]

_MODELS = ("main", "interactions", "quadratic")

_MIN_GAIN = 1e-12

Plots = Sequence[Sequence[Sequence[float]]]


@_equation("EQ-MEAS-DOE-080")
def _model_row(point: Sequence[float], model: str) -> list[float]:
    """Expand one run into its model terms.

    Args:
        point: Factor levels of the run.
        model: ``"main"``, ``"interactions"`` or ``"quadratic"``.

    Returns:
        The intercept, the main effects, then the two-factor products and the
        squares when the model contains them.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation is evaluated.

    """
    q = len(point)
    row = [1.0, *point]
    if model in ("interactions", "quadratic"):
        row.extend(point[i] * point[j] for i in range(q) for j in range(i + 1, q))
    if model == "quadratic":
        row.extend(x * x for x in point)
    return row


@_equation("EQ-MEAS-DOE-080")
def _check_model(model: str) -> None:
    """Refuse an unknown model name.

    Args:
        model: Candidate model name.

    Raises:
        ValueError: If ``model`` is not one of the three names.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation is evaluated.

    """
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}")


@_equation("EQ-MEAS-DOE-080")
def _check_plots(plots: Plots) -> int:
    """Validate the whole plots and return the number of factors.

    Args:
        plots: Whole plots, each a sequence of runs, each run a sequence of
            factor levels.

    Returns:
        The number of factors.

    Raises:
        ValueError: If there is no plot, a plot is empty, the runs have
            different lengths or a level is not finite.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation is evaluated.

    """
    if len(plots) == 0 or any(len(plot) == 0 for plot in plots):
        raise ValueError("need at least one whole plot and every plot needs a run")
    q = len(plots[0][0])
    if q == 0:
        raise ValueError("need at least one factor")
    for plot in plots:
        for run in plot:
            if len(run) != q:
                raise ValueError("every run needs the same number of factors")
            for x in run:
                require_finite_real(x, name="factor level")
    return q


@_equation("EQ-MEAS-DOE-080")
@_scientific_method(
    "uncertis.split_plot_model_matrix", operation="measurement.design.model_matrix"
)
def split_plot_model_matrix(
    runs: Sequence[Sequence[float]], model: str = "interactions"
) -> list[list[float]]:
    """Return the model matrix of a list of runs.

    Args:
        runs: Factor levels of each run.
        model: ``"main"`` (intercept and main effects), ``"interactions"``
            (adds the two-factor products) or ``"quadratic"`` (adds the
            squares).

    Returns:
        One row of model terms per run.

    Raises:
        ValueError: If the model name is unknown or there are no runs.

    References:
        [EQ-MEAS-DOE-080]. No mathematical equation is evaluated.

    """
    _check_model(model)
    if len(runs) == 0:
        raise ValueError("need at least one run")
    return [_model_row(run, model) for run in runs]


@_equation("EQ-MEAS-DOE-080")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Split-Plot Designs for Response Surface Experiments, Eqs. (5)-(7), p. 349",
    review="equation_read",
    relation="background",
    note=(
        "Gives GLS information with covariance I plus the whole-plot incidence "
        "product scaled by the variance ratio. The code computes it without a "
        "dense inverse."
    ),
)
@_scientific_method(
    "uncertis.split_plot_information",
    operation="measurement.design.split_plot_information_matrix",
)
def split_plot_information(
    plots: Plots, ratio: float, model: str = "interactions"
) -> list[list[float]]:
    """Return the generalized-least-squares information of a split-plot design.

    The information, in units of ``1 / sigma^2``, is
    ``X' V^-1 X = X'X - sum_j c_j s_j s_j'`` with ``c_j = eta / (1 + k_j eta)``
    for a whole plot of ``k_j`` runs and ``s_j`` the column sums of its model
    matrix [EQ-MEAS-DOE-080].

    Args:
        plots: Whole plots; each plot is a sequence of runs and each run a
            sequence of factor levels.
        ratio: Known variance ratio ``eta = sigma_w^2 / sigma^2 >= 0``.
        model: Model terms, see :func:`split_plot_model_matrix`.

    Returns:
        The ``p x p`` information matrix.

    Raises:
        ValueError: If the layout is invalid or ``ratio`` is negative.

    References:
        [EQ-MEAS-DOE-080], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    _check_plots(plots)
    eta = require_finite_real(ratio, name="ratio")
    if eta < 0.0:
        raise ValueError("ratio must be nonnegative")
    p = len(_model_row(plots[0][0], model))
    info = [[0.0] * p for _ in range(p)]
    for plot in plots:
        sums = [0.0] * p
        for run in plot:
            row = _model_row(run, model)
            for a in range(p):
                sums[a] += row[a]
                ra = row[a]
                info_a = info[a]
                for b in range(a, p):
                    info_a[b] += ra * row[b]
        c = eta / (1.0 + len(plot) * eta)
        for a in range(p):
            for b in range(a, p):
                info[a][b] -= c * sums[a] * sums[b]
    for a in range(p):
        for b in range(a):
            info[a][b] = info[b][a]
    return info


@_equation("EQ-MEAS-DOE-081")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Split-Plot Designs for Response Surface Experiments, Eqs. (5)-(7), p. 349",
    review="equation_read",
    relation="background",
    note=(
        "Gives the determinant of the residual-variance-scaled GLS information. "
        "The implementation computes its logarithm, preserving the ordering."
    ),
)
@_scientific_method(
    "uncertis.split_plot_d_criterion",
    operation="measurement.design.split_plot_criterion",
)
def split_plot_d_criterion(
    plots: Plots, ratio: float, model: str = "interactions"
) -> float:
    """Return the log-determinant of the split-plot information.

    Args:
        plots: Whole plots, see :func:`split_plot_information`.
        ratio: Known variance ratio ``eta >= 0``.
        model: Model terms.

    Returns:
        ``log det (X' V^-1 X)``; ``-inf`` when the information is singular.
        At ``ratio = 0`` this is ``log det X'X``, the criterion of a
        completely randomized design [EQ-MEAS-DOE-081].

    References:
        [EQ-MEAS-DOE-081], [REF-JONES-NACHTSHEIM-2009].

    """
    info = split_plot_information(plots, ratio, model)
    try:
        return log_det_spd(tuple(tuple(row) for row in info))
    except ValueError:
        return -math.inf


@dataclass(frozen=True)
class SplitPlotExchangeResult:
    """The best design found by coordinate exchange.

    Args:
        plots: The design, whole plots of runs of factor levels; the first
            ``n_hard`` factors are constant within a whole plot.
        log_det: ``log det`` of its information.
        starts: Number of random starts.
        start_log_dets: The ``log det`` reached from each start.
        evaluations: Number of information evaluations.
        n_hard: Number of hard-to-change factors.
        ratio: Variance ratio used.
        model: Model terms.

    References:
        [EQ-MEAS-DOE-082], [REF-JONES-NACHTSHEIM-2009].

    """

    plots: tuple[tuple[tuple[float, ...], ...], ...]
    log_det: float
    starts: int
    start_log_dets: tuple[float, ...]
    evaluations: int
    n_hard: int
    ratio: float
    model: str


@_equation("EQ-MEAS-DOE-081")
@_equation("EQ-MEAS-DOE-082")
def _exchange_once(
    plots: list[list[list[float]]],
    n_hard: int,
    levels: Sequence[float],
    ratio: float,
    model: str,
    max_passes: int,
) -> tuple[float, int]:
    """Run coordinate exchange to a fixed point from the given start.

    The design is changed in place. Every hard-to-change coordinate of a whole
    plot (set in all its runs) and every easy-to-change coordinate of a run is
    visited in a fixed order and moved to the candidate level with the largest
    criterion when that improves it.

    Args:
        plots: The design, modified in place.
        n_hard: Number of hard-to-change factors.
        levels: Candidate levels.
        ratio: Variance ratio.
        model: Model terms.
        max_passes: Largest number of sweeps.

    Returns:
        The final criterion and the number of evaluations.

    References:
        [EQ-MEAS-DOE-082]. The criterion of [EQ-MEAS-DOE-081] is evaluated.

    """
    q = len(plots[0][0])
    best = split_plot_d_criterion(plots, ratio, model)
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
                    value = split_plot_d_criterion(plots, ratio, model)
                    evaluations += 1
                    if value > best + _MIN_GAIN:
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
                        value = split_plot_d_criterion(plots, ratio, model)
                        evaluations += 1
                        if value > best + _MIN_GAIN:
                            best, chosen = value, level
                    run[factor] = chosen
                    changed = changed or chosen != current
        if not changed:
            break
    return best, evaluations


@_equation("EQ-MEAS-DOE-080")
@_equation("EQ-MEAS-DOE-081")
@_equation("EQ-MEAS-DOE-082")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Optimal Split-Plot Designs, pp. 351-352; Eqs. (5)-(7)",
    review="locator_checked",
    relation="background",
    note=(
        "Identifies coordinate exchange as an approach to the split-plot D "
        "criterion. The finite-level updates, initializations and stopping rule "
        "are the package implementation."
    ),
)
@_scientific_method(
    "uncertis.split_plot_coordinate_exchange",
    operation="measurement.design.split_plot_exchange_search",
)
def split_plot_coordinate_exchange(
    plot_sizes: Sequence[int],
    n_hard: int,
    n_easy: int,
    ratio: float,
    *,
    model: str = "interactions",
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
    starts: int = 10,
    max_passes: int = 50,
    seed: int | RandomStream | None = None,
) -> SplitPlotExchangeResult:
    """Search a D-optimal split-plot design by coordinate exchange.

    Each start draws every hard-to-change setting once per whole plot and
    every easy-to-change setting once per run from ``levels``, then sweeps
    the coordinates, moving each to its best candidate level until a sweep
    changes nothing [EQ-MEAS-DOE-082]. The design with the largest ``log
    det`` of the information of [EQ-MEAS-DOE-080] over the starts is
    returned.

    Args:
        plot_sizes: Number of runs of each whole plot.
        n_hard: Number of hard-to-change factors (the leading columns).
        n_easy: Number of easy-to-change factors.
        ratio: Known variance ratio ``eta >= 0``.
        model: Model terms, see :func:`split_plot_model_matrix`.
        levels: Candidate levels of every factor, at least two.
        starts: Number of random starts, at least one.
        max_passes: Largest number of sweeps per start.
        seed: Integer seed, stream, or ``None`` for fresh entropy.

    Returns:
        The best design and the search record.

    Raises:
        ValueError: If a size, count or level list is invalid.

    References:
        [EQ-MEAS-DOE-082], [EQ-MEAS-DOE-081], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    if len(plot_sizes) == 0 or any(
        isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in plot_sizes
    ):
        raise ValueError("plot_sizes must be positive integers")
    for name, count in (("n_hard", n_hard), ("n_easy", n_easy)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if n_hard + n_easy < 1:
        raise ValueError("need at least one factor")
    if isinstance(starts, bool) or not isinstance(starts, int) or starts < 1:
        raise ValueError("starts must be a positive integer")
    if isinstance(max_passes, bool) or not isinstance(max_passes, int):
        raise ValueError("max_passes must be a positive integer")
    if max_passes < 1:
        raise ValueError("max_passes must be a positive integer")
    grid = [require_finite_real(x, name="level") for x in levels]
    if len(set(grid)) < 2:
        raise ValueError("need at least two distinct candidate levels")
    eta = require_finite_real(ratio, name="ratio")
    if eta < 0.0:
        raise ValueError("ratio must be nonnegative")
    rng = resolve_stream(seed).generator()
    q = n_hard + n_easy
    best_plots: list[list[list[float]]] | None = None
    best_value = -math.inf
    values: list[float] = []
    total = 0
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
        value, count = _exchange_once(plots, n_hard, grid, eta, model, max_passes)
        total += count
        values.append(value)
        if best_plots is None or value > best_value:
            best_plots, best_value = [[run[:] for run in p] for p in plots], value
    assert best_plots is not None
    assert all(len(run) == q for plot in best_plots for run in plot)
    return SplitPlotExchangeResult(
        plots=tuple(tuple(tuple(run) for run in plot) for plot in best_plots),
        log_det=best_value,
        starts=starts,
        start_log_dets=tuple(values),
        evaluations=total,
        n_hard=n_hard,
        ratio=eta,
        model=model,
    )
