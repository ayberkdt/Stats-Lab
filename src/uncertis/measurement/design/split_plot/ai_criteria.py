"""A- and I-optimal split-plot designs and split-split-plot layouts.

The D-optimal split-plot search of
:mod:`uncertis.measurement.design.split_plot.d_optimal` maximizes the log-determinant of
the generalized-least-squares information ``M(eta)``. Two other criteria of the
covariance ``sigma^2 M^-1`` of the fixed effects are added here. The A criterion is the
trace of ``M^-1``; the I criterion is the average prediction variance over the design
region, which for a polynomial model is ``tr(M^-1 R)`` with ``R`` the exact moment
matrix of the model terms over the region [EQ-MEAS-DOE-090], [EQ-MEAS-DOE-091]. A
coordinate exchange over the hard-to-change and easy-to-change factors searches for the
design that minimizes either of them (or maximizes the D criterion) [EQ-MEAS-DOE-092].

A split-split-plot layout has three error strata: whole plots, subplots within
whole plots and runs (sub-subplots) within subplots, with known variance
ratios ``eta_w = sigma_w^2 / sigma^2`` and ``eta_s = sigma_s^2 / sigma^2``.
The information, the D criterion and the generalized-least-squares fit have a
closed form that needs only the model matrix and column sums
[EQ-MEAS-DOE-093], [EQ-MEAS-DOE-094]. For the balanced layout of a three-way
factorial the expected mean squares of the three error strata and of the
main-effect contrasts are given in closed form [EQ-MEAS-DOE-095].

Assumptions:
    The whole-plot, subplot and run errors are independent normal with known
    variance ratios; the model terms are the intercept, the main effects and,
    on request, the two-factor products and squares. The I criterion is the
    mean prediction variance of the mean response (the variance of the
    fixed-effect prediction, without the error of a new observation) over a
    box region.

Common pitfalls:
    - All criteria depend on the variance ratios. A design that is optimal at
      one ratio is generally not optimal at another.
    - The I criterion depends on the region; the default is the box spanned
      by the smallest and the largest candidate level of every factor.
    - Coordinate exchange is a local search of a discrete problem; only an
      enumeration on a small case proves the optimum.
    - With one run per subplot, the subplot and the run errors cannot be
      told apart: the information then equals the split-plot information at
      the ratio ``eta_w / (1 + eta_s)``, scaled by ``1 / (1 + eta_s)``.

References:
    [REF-JONES-NACHTSHEIM-2009], [EQ-MEAS-DOE-090], [EQ-MEAS-DOE-091],
    [EQ-MEAS-DOE-092], [EQ-MEAS-DOE-093], [EQ-MEAS-DOE-094],
    [EQ-MEAS-DOE-095].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import count_at_least as _positive_int
from uncertis.measurement.design.split_plot._shared import tuple_matrix as _tuple_matrix
from uncertis.measurement.design.split_plot.d_optimal import (
    split_plot_information,
    split_plot_model_matrix,
)
from uncertis.numerics.linalg import inverse_spd, log_det_spd, solve_spd

__all__ = [
    "SplitPlotCriterionResult",
    "SplitSplitPlotFit",
    "ThreeStratumMeanSquares",
    "balanced_three_stratum_mean_squares",
    "model_term_exponents",
    "region_moment_matrix",
    "split_plot_a_criterion",
    "split_plot_criterion_exchange",
    "split_plot_i_criterion",
    "split_split_plot_d_criterion",
    "split_split_plot_gls",
    "split_split_plot_information",
]

_MODELS = ("main", "interactions", "quadratic")
_CRITERIA = ("A", "I", "D")
_MIN_GAIN = 1e-12

Plots = Sequence[Sequence[Sequence[float]]]
Layout = Sequence[Sequence[Sequence[Sequence[float]]]]
Responses = Sequence[Sequence[Sequence[float]]]


@_equation("EQ-MEAS-DOE-090")
def _check_model(model: str) -> None:
    """Refuse an unknown model name.

    Args:
        model: Candidate model name.

    Raises:
        ValueError: If ``model`` is not one of the three names.

    References:
        [EQ-MEAS-DOE-090]. No mathematical equation is evaluated.

    """
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}")


@_equation("EQ-MEAS-DOE-093")
def _check_ratio(value: float, name: str) -> float:
    """Return a finite nonnegative variance ratio.

    Args:
        value: Candidate ratio.
        name: Name used in the message.

    Returns:
        The ratio as a float.

    Raises:
        ValueError: If the ratio is negative or not finite.

    References:
        [EQ-MEAS-DOE-093]. No mathematical equation is evaluated.

    """
    eta = require_finite_real(value, name=name)
    if eta < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return eta


@_equation("EQ-MEAS-DOE-091")
@_scientific_method(
    "uncertis.model_term_exponents", operation="measurement.design.model_terms"
)
def model_term_exponents(
    n_factors: int, model: str = "interactions"
) -> list[tuple[int, ...]]:
    """Return the exponent vector of every model term.

    The order matches :func:`uncertis.measurement.design.split_plot_model_matrix`: the
    intercept, the main effects, the two-factor products (``i < j``) and the
    squares.

    Args:
        n_factors: Number of factors, at least one.
        model: ``"main"``, ``"interactions"`` or ``"quadratic"``.

    Returns:
        One exponent tuple of length ``n_factors`` per model term.

    Raises:
        ValueError: If the model is unknown or ``n_factors`` is invalid.

    References:
        [EQ-MEAS-DOE-091]. No mathematical equation is evaluated.

    """
    _check_model(model)
    q = _positive_int(n_factors, "n_factors")
    zero = [0] * q

    def unit(*positions: int, power: int = 1) -> tuple[int, ...]:
        """Return the exponent vector with ``power`` at the given positions.

        Args:
            *positions: Factor indices carrying an exponent.
            power: The exponent placed at each position.

        Returns:
            The exponent tuple.

        References:
            [EQ-MEAS-DOE-091]. No mathematical equation is evaluated.

        """
        e = zero[:]
        for position in positions:
            e[position] = power
        return tuple(e)

    terms = [tuple(zero)]
    terms.extend(unit(i) for i in range(q))
    if model in ("interactions", "quadratic"):
        terms.extend(unit(i, j) for i in range(q) for j in range(i + 1, q))
    if model == "quadratic":
        terms.extend(unit(i, power=2) for i in range(q))
    return terms


@_equation("EQ-MEAS-DOE-091")
def _interval_moment(power: int, lower: float, upper: float) -> float:
    """Return the mean of ``x^power`` for ``x`` uniform on ``[lower, upper]``.

    Args:
        power: Nonnegative integer power.
        lower: Lower end of the interval.
        upper: Upper end, larger than ``lower``.

    Returns:
        ``(upper^(m+1) - lower^(m+1)) / ((m + 1)(upper - lower))``.

    References:
        [EQ-MEAS-DOE-091].

    """
    return (upper ** (power + 1) - lower ** (power + 1)) / (
        (power + 1) * (upper - lower)
    )


@_equation("EQ-MEAS-DOE-091")
@_scientific_method(
    "uncertis.region_moment_matrix", operation="measurement.design.model_moment_matrix"
)
def region_moment_matrix(
    n_factors: int,
    model: str = "interactions",
    lower: float = -1.0,
    upper: float = 1.0,
) -> list[list[float]]:
    """Return the moment matrix of the model terms over a box region.

    Entry ``(a, b)`` is the mean of ``f_a(x) f_b(x)`` for ``x`` uniform on
    ``[lower, upper]^q``. Because the terms are monomials, the entry is the
    product over the factors of the one-dimensional moment of the summed
    exponents, so it is exact up to rounding [EQ-MEAS-DOE-091].

    Args:
        n_factors: Number of factors.
        model: Model terms, see :func:`model_term_exponents`.
        lower: Lower end of every factor's range.
        upper: Upper end, larger than ``lower``.

    Returns:
        The symmetric ``p x p`` moment matrix.

    Raises:
        ValueError: If the model is unknown or the interval is empty.

    References:
        [EQ-MEAS-DOE-091].

    """
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    if hi <= lo:
        raise ValueError("upper must exceed lower")
    terms = model_term_exponents(n_factors, model)
    cache: dict[int, float] = {}

    def moment(power: int) -> float:
        """Return the cached one-dimensional moment of the given power.

        Args:
            power: Nonnegative integer power.

        Returns:
            The mean of ``x^power`` over the interval.

        References:
            [EQ-MEAS-DOE-091].

        """
        if power not in cache:
            cache[power] = _interval_moment(power, lo, hi)
        return cache[power]

    p = len(terms)
    out = [[0.0] * p for _ in range(p)]
    for a in range(p):
        for b in range(a, p):
            value = 1.0
            for ea, eb in zip(terms[a], terms[b], strict=True):
                value *= moment(ea + eb)
            out[a][b] = out[b][a] = value
    return out


@_equation("EQ-MEAS-DOE-090")
def _a_from_information(info: Sequence[Sequence[float]]) -> float:
    """Return ``tr(M^-1)`` or infinity for a singular information.

    Args:
        info: Information matrix.

    Returns:
        The trace of the inverse.

    References:
        [EQ-MEAS-DOE-090].

    """
    try:
        inv = inverse_spd(_tuple_matrix(info))
    except ValueError:
        return math.inf
    return math.fsum(inv[i][i] for i in range(len(inv)))


@_equation("EQ-MEAS-DOE-090")
def _i_from_information(
    info: Sequence[Sequence[float]], moments: Sequence[Sequence[float]]
) -> float:
    """Return ``tr(M^-1 R)`` or infinity for a singular information.

    Args:
        info: Information matrix ``M``.
        moments: Region moment matrix ``R``.

    Returns:
        The average prediction variance in units of ``sigma^2``.

    References:
        [EQ-MEAS-DOE-090].

    """
    try:
        inv = inverse_spd(_tuple_matrix(info))
    except ValueError:
        return math.inf
    p = len(inv)
    return math.fsum(inv[a][b] * moments[b][a] for a in range(p) for b in range(p))


@_equation("EQ-MEAS-DOE-090")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=(
        "Split-Plot Designs for Response Surface Experiments, Eqs. (6) and (8), "
        "p. 349"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Gives the information inverse and a moment-weighted trace. The A "
        "criterion here uses the unweighted trace, which is a separate choice."
    ),
)
@_scientific_method(
    "uncertis.split_plot_a_criterion",
    operation="measurement.design.split_plot_criterion",
)
def split_plot_a_criterion(
    plots: Plots, ratio: float, model: str = "interactions"
) -> float:
    """Return the A criterion ``tr(M^-1)`` of a split-plot design.

    Args:
        plots: Whole plots; each plot is a sequence of runs and each run a
            sequence of factor levels.
        ratio: Known variance ratio ``eta >= 0``.
        model: Model terms.

    Returns:
        The trace of the inverse generalized-least-squares information, in
        units of ``sigma^2`` (smaller is better); ``inf`` when the
        information is singular. At ``ratio = 0`` it is ``tr((X'X)^-1)``, the
        value of a completely randomized design with the same runs
        [EQ-MEAS-DOE-090].

    Raises:
        ValueError: If the layout, the ratio or the model is invalid.

    References:
        [EQ-MEAS-DOE-090], [REF-JONES-NACHTSHEIM-2009].

    """
    return _a_from_information(split_plot_information(plots, ratio, model))


@_equation("EQ-MEAS-DOE-090")
@_equation("EQ-MEAS-DOE-091")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Split-Plot Designs for Response Surface Experiments, Eq. (8), p. 349",
    review="equation_read",
    relation="background",
    note=(
        "Gives the trace of inverse information times region moment matrix. The "
        "function normalizes the moments for its specified box."
    ),
)
@_scientific_method(
    "uncertis.split_plot_i_criterion",
    operation="measurement.design.split_plot_criterion",
)
def split_plot_i_criterion(
    plots: Plots,
    ratio: float,
    model: str = "interactions",
    *,
    lower: float = -1.0,
    upper: float = 1.0,
) -> float:
    """Return the I criterion, the average prediction variance of a design.

    The prediction variance of the mean response at ``x`` is
    ``f(x)' M^-1 f(x)`` in units of ``sigma^2``; its average over the box
    ``[lower, upper]^q`` is ``tr(M^-1 R)`` with ``R`` the exact moment matrix
    of [EQ-MEAS-DOE-091] [EQ-MEAS-DOE-090].

    Args:
        plots: Whole plots, see :func:`split_plot_a_criterion`.
        ratio: Known variance ratio ``eta >= 0``.
        model: Model terms.
        lower: Lower end of every factor's range.
        upper: Upper end of every factor's range.

    Returns:
        The average prediction variance (smaller is better); ``inf`` when
        the information is singular.

    Raises:
        ValueError: If the layout, the ratio, the model or the region is
            invalid.

    References:
        [EQ-MEAS-DOE-090], [EQ-MEAS-DOE-091], [REF-JONES-NACHTSHEIM-2009].

    """
    info = split_plot_information(plots, ratio, model)
    moments = region_moment_matrix(len(plots[0][0]), model, lower, upper)
    return _i_from_information(info, moments)


@dataclass(frozen=True)
class SplitPlotCriterionResult:
    """The best design found by coordinate exchange for one criterion.

    Args:
        plots: The design, whole plots of runs of factor levels; the first
            ``n_hard`` factors are constant within a whole plot.
        criterion: ``"A"``, ``"I"`` or ``"D"``.
        value: The criterion of the design: ``tr(M^-1)``, the average
            prediction variance or ``log det M``.
        starts: Number of random starts.
        start_values: The criterion reached from each start (``inf`` for A
            and I and ``-inf`` for D when the start stayed singular).
        evaluations: Number of criterion evaluations.
        n_hard: Number of hard-to-change factors.
        ratio: Variance ratio used.
        model: Model terms.
        lower: Lower end of the region used by the I criterion.
        upper: Upper end of the region used by the I criterion.

    References:
        [EQ-MEAS-DOE-092], [REF-JONES-NACHTSHEIM-2009].

    """

    plots: tuple[tuple[tuple[float, ...], ...], ...]
    criterion: str
    value: float
    starts: int
    start_values: tuple[float, ...]
    evaluations: int
    n_hard: int
    ratio: float
    model: str
    lower: float
    upper: float


@_equation("EQ-MEAS-DOE-090")
@_equation("EQ-MEAS-DOE-092")
def _loss(
    plots: Plots,
    ratio: float,
    model: str,
    criterion: str,
    moments: Sequence[Sequence[float]],
) -> float:
    """Return the quantity the exchange minimizes.

    Args:
        plots: The design.
        ratio: Variance ratio.
        model: Model terms.
        criterion: ``"A"``, ``"I"`` or ``"D"``.
        moments: Region moment matrix (used by ``"I"``).

    Returns:
        ``tr(M^-1)``, ``tr(M^-1 R)`` or ``-log det M``; ``inf`` when the
        information is singular.

    References:
        [EQ-MEAS-DOE-092]. The criteria of [EQ-MEAS-DOE-090] are evaluated.

    """
    info = split_plot_information(plots, ratio, model)
    if criterion == "A":
        return _a_from_information(info)
    if criterion == "I":
        return _i_from_information(info, moments)
    try:
        return -log_det_spd(_tuple_matrix(info))
    except ValueError:
        return math.inf


@_equation("EQ-MEAS-DOE-092")
def _improves(candidate: float, best: float) -> bool:
    """Tell whether ``candidate`` beats ``best`` by more than the tolerance.

    Args:
        candidate: Loss of the trial design.
        best: Loss of the current design.

    Returns:
        ``True`` when ``candidate`` is finite and below ``best`` by more than
        a relative ``1e-12``.

    References:
        [EQ-MEAS-DOE-092]. No mathematical equation is evaluated.

    """
    if not math.isfinite(candidate):
        return False
    if not math.isfinite(best):
        return True
    return candidate < best - _MIN_GAIN * max(1.0, abs(best))


@_equation("EQ-MEAS-DOE-090")
@_equation("EQ-MEAS-DOE-092")
def _exchange_loss(
    plots: list[list[list[float]]],
    n_hard: int,
    levels: Sequence[float],
    ratio: float,
    model: str,
    criterion: str,
    moments: Sequence[Sequence[float]],
    max_passes: int,
) -> tuple[float, int]:
    """Run coordinate exchange to a fixed point, minimizing the loss.

    The design is changed in place. Every hard-to-change coordinate of a
    whole plot (set in all its runs) and every easy-to-change coordinate of
    a run is visited in a fixed order and moved to the candidate level with
    the smallest loss when that improves it.

    Args:
        plots: The design, modified in place.
        n_hard: Number of hard-to-change factors.
        levels: Candidate levels.
        ratio: Variance ratio.
        model: Model terms.
        criterion: ``"A"``, ``"I"`` or ``"D"``.
        moments: Region moment matrix.
        max_passes: Largest number of sweeps.

    Returns:
        The final loss and the number of evaluations.

    References:
        [EQ-MEAS-DOE-092]. The criteria of [EQ-MEAS-DOE-090] are evaluated.

    """
    q = len(plots[0][0])
    best = _loss(plots, ratio, model, criterion, moments)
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
                    value = _loss(plots, ratio, model, criterion, moments)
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
                        value = _loss(plots, ratio, model, criterion, moments)
                        evaluations += 1
                        if _improves(value, best):
                            best, chosen = value, level
                    run[factor] = chosen
                    changed = changed or chosen != current
        if not changed:
            break
    return best, evaluations


@_equation("EQ-MEAS-DOE-090")
@_equation("EQ-MEAS-DOE-092")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Optimal Split-Plot Designs, pp. 351-352; Eqs. (5) and (8)",
    review="locator_checked",
    relation="background",
    note=(
        "Describes coordinate exchange for D and gives the integrated variance "
        "criterion. This finite-level, multistart A/I/D search is an extension."
    ),
)
@_scientific_method(
    "uncertis.split_plot_criterion_exchange",
    operation="measurement.design.split_plot_optimal_design",
)
def split_plot_criterion_exchange(
    plot_sizes: Sequence[int],
    n_hard: int,
    n_easy: int,
    ratio: float,
    *,
    criterion: str = "I",
    model: str = "interactions",
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
    starts: int = 10,
    max_passes: int = 50,
    seed: int | RandomStream | None = None,
) -> SplitPlotCriterionResult:
    """Search an A-, I- or D-optimal split-plot design by coordinate exchange.

    Each start draws every hard-to-change setting once per whole plot and
    every easy-to-change setting once per run from ``levels``, then sweeps
    the coordinates, moving each to the candidate level with the best
    criterion until a sweep changes nothing [EQ-MEAS-DOE-092]. The best
    design over the starts is returned. The I criterion averages over the
    box spanned by the smallest and the largest candidate level.

    Args:
        plot_sizes: Number of runs of each whole plot.
        n_hard: Number of hard-to-change factors (the leading columns).
        n_easy: Number of easy-to-change factors.
        ratio: Known variance ratio ``eta >= 0``.
        criterion: ``"A"`` (minimize ``tr M^-1``), ``"I"`` (minimize the
            average prediction variance) or ``"D"`` (maximize ``log det M``).
        model: Model terms.
        levels: Candidate levels of every factor, at least two.
        starts: Number of random starts, at least one.
        max_passes: Largest number of sweeps per start.
        seed: Integer seed, stream, or ``None`` for fresh entropy.

    Returns:
        The best design and the search record.

    Raises:
        ValueError: If a size, count, level list, criterion or model is
            invalid.

    References:
        [EQ-MEAS-DOE-092], [EQ-MEAS-DOE-090], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}")
    if len(plot_sizes) == 0:
        raise ValueError("plot_sizes must be positive integers")
    for size in plot_sizes:
        _positive_int(size, "plot_sizes entry")
    if isinstance(n_hard, bool) or not isinstance(n_hard, int) or n_hard < 0:
        raise ValueError("n_hard must be a nonnegative integer")
    if isinstance(n_easy, bool) or not isinstance(n_easy, int) or n_easy < 0:
        raise ValueError("n_easy must be a nonnegative integer")
    if n_hard + n_easy < 1:
        raise ValueError("need at least one factor")
    _positive_int(starts, "starts")
    _positive_int(max_passes, "max_passes")
    grid = [require_finite_real(x, name="level") for x in levels]
    if len(set(grid)) < 2:
        raise ValueError("need at least two distinct candidate levels")
    eta = _check_ratio(ratio, "ratio")
    lo, hi = min(grid), max(grid)
    moments = region_moment_matrix(n_hard + n_easy, model, lo, hi)
    rng = resolve_stream(seed).generator()
    best_plots: list[list[list[float]]] | None = None
    best_loss = math.inf
    losses: list[float] = []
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
        loss, count = _exchange_loss(
            plots, n_hard, grid, eta, model, criterion, moments, max_passes
        )
        total += count
        losses.append(loss)
        if best_plots is None or loss < best_loss:
            best_plots, best_loss = [[run[:] for run in p] for p in plots], loss
    assert best_plots is not None

    def natural(loss: float) -> float:
        """Convert a loss back to the criterion in its natural units.

        Args:
            loss: Quantity minimized by the exchange.

        Returns:
            The loss, or its negative for the D criterion.

        References:
            [EQ-MEAS-DOE-092]. No mathematical equation is evaluated.

        """
        return -loss if criterion == "D" else loss

    return SplitPlotCriterionResult(
        plots=tuple(tuple(tuple(run) for run in plot) for plot in best_plots),
        criterion=criterion,
        value=natural(best_loss),
        starts=starts,
        start_values=tuple(natural(v) for v in losses),
        evaluations=total,
        n_hard=n_hard,
        ratio=eta,
        model=model,
        lower=lo,
        upper=hi,
    )


# ----------------------------------------------------------------------
# Three strata
# ----------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-093")
def _check_layout(layout: Layout) -> int:
    """Validate a three-stratum layout and return the number of factors.

    Args:
        layout: Whole plots, each a sequence of subplots, each a sequence of
            runs, each a sequence of factor levels.

    Returns:
        The number of factors.

    Raises:
        ValueError: If a stratum is empty, the runs differ in length or a
            level is not finite.

    References:
        [EQ-MEAS-DOE-093]. No mathematical equation is evaluated.

    """
    if len(layout) == 0 or any(len(plot) == 0 for plot in layout):
        raise ValueError("need at least one whole plot and every plot a subplot")
    if any(len(sub) == 0 for plot in layout for sub in plot):
        raise ValueError("every subplot needs at least one run")
    q = len(layout[0][0][0])
    if q == 0:
        raise ValueError("need at least one factor")
    for plot in layout:
        for sub in plot:
            for run in sub:
                if len(run) != q:
                    raise ValueError("every run needs the same number of factors")
                for x in run:
                    require_finite_real(x, name="factor level")
    return q


@_equation("EQ-MEAS-DOE-093")
@_equation("EQ-MEAS-DOE-094")
def _three_stratum_sums(
    layout: Layout,
    responses: Responses | None,
    eta_w: float,
    eta_s: float,
    model: str,
) -> tuple[list[list[float]], list[float]]:
    """Accumulate ``X' V^-1 X`` and ``X' V^-1 y`` of a three-stratum layout.

    For a subplot of ``k`` runs let ``d = 1 / (1 + k eta_s)`` and
    ``c = eta_s d``; for a whole plot let ``t = sum d s`` over its subplots
    (``s`` the subplot column sums of ``X``) and ``tau = sum k d``. Then
    ``X' V^-1 X = X'X - sum c s s' - sum (eta_w / (1 + eta_w tau)) t t'`` and
    ``X' V^-1 y`` follows the same pattern with the subplot response sums
    [EQ-MEAS-DOE-093].

    Args:
        layout: The layout.
        responses: Responses in the layout's shape, or ``None`` when only the
            information is wanted.
        eta_w: Whole-plot variance ratio.
        eta_s: Subplot variance ratio.
        model: Model terms.

    Returns:
        The information matrix and the vector ``X' V^-1 y`` (zeros when
        ``responses`` is ``None``).

    References:
        [EQ-MEAS-DOE-093], [EQ-MEAS-DOE-094].

    """
    p = len(split_plot_model_matrix([layout[0][0][0]], model)[0])
    info = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for j, plot in enumerate(layout):
        t = [0.0] * p
        t_y = 0.0
        tau = 0.0
        for ell, sub in enumerate(plot):
            rows = split_plot_model_matrix(sub, model)
            k = len(sub)
            d = 1.0 / (1.0 + k * eta_s)
            c = eta_s * d
            sums = [0.0] * p
            xy = [0.0] * p
            y_sum = 0.0
            for idx, row in enumerate(rows):
                y_val = 0.0 if responses is None else responses[j][ell][idx]
                y_sum += y_val
                for a in range(p):
                    sums[a] += row[a]
                    xy[a] += row[a] * y_val
                    for b in range(a, p):
                        info[a][b] += row[a] * row[b]
            for a in range(p):
                for b in range(a, p):
                    info[a][b] -= c * sums[a] * sums[b]
                rhs[a] += xy[a] - c * sums[a] * y_sum
                t[a] += d * sums[a]
            t_y += d * y_sum
            tau += k * d
        g = eta_w / (1.0 + eta_w * tau)
        for a in range(p):
            for b in range(a, p):
                info[a][b] -= g * t[a] * t[b]
            rhs[a] -= g * t[a] * t_y
    for a in range(p):
        for b in range(a):
            info[a][b] = info[b][a]
    return info, rhs


@_equation("EQ-MEAS-DOE-080")
@_equation("EQ-MEAS-DOE-093")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Equation (6) supplies two variance components. The separate Jones and "
        "Goos 2009 paper is listed but this review does not derive the "
        "three-component information matrix."
    ),
)
@_scientific_method(
    "uncertis.split_split_plot_information",
    operation="measurement.design.gls_information_matrix",
)
def split_split_plot_information(
    layout: Layout,
    ratio_whole: float,
    ratio_sub: float,
    model: str = "interactions",
) -> list[list[float]]:
    """Return the generalized-least-squares information of three strata.

    With ``V = I + eta_s Z_s Z_s' + eta_w Z_w Z_w'`` (``Z_s`` and ``Z_w`` the
    subplot and whole-plot indicators) the information in units of
    ``1 / sigma^2`` is ``X' V^-1 X`` [EQ-MEAS-DOE-093]. Without subplot
    variance (``ratio_sub = 0``) it is the split-plot information of
    [EQ-MEAS-DOE-080] with the subplots merged into whole plots' runs; with
    one run per subplot it is the split-plot information at ratio
    ``eta_w / (1 + eta_s)`` divided by ``1 + eta_s``.

    Args:
        layout: Whole plots of subplots of runs of factor levels.
        ratio_whole: Known ratio ``eta_w = sigma_w^2 / sigma^2 >= 0``.
        ratio_sub: Known ratio ``eta_s = sigma_s^2 / sigma^2 >= 0``.
        model: Model terms.

    Returns:
        The ``p x p`` information matrix.

    Raises:
        ValueError: If the layout, a ratio or the model is invalid.

    References:
        [EQ-MEAS-DOE-093], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    _check_layout(layout)
    eta_w = _check_ratio(ratio_whole, "ratio_whole")
    eta_s = _check_ratio(ratio_sub, "ratio_sub")
    info, _ = _three_stratum_sums(layout, None, eta_w, eta_s, model)
    return info


@_equation("EQ-MEAS-DOE-093")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where="Split-Plot Designs for Response Surface Experiments, Eq. (5), p. 349",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the determinant of GLS information as design criterion. The "
        "third variance stratum comes from extending the two-level model."
    ),
)
@_scientific_method(
    "uncertis.split_split_plot_d_criterion",
    operation="measurement.design.split_plot_criterion",
)
def split_split_plot_d_criterion(
    layout: Layout,
    ratio_whole: float,
    ratio_sub: float,
    model: str = "interactions",
) -> float:
    """Return the log-determinant of the three-stratum information.

    Args:
        layout: Whole plots of subplots of runs of factor levels.
        ratio_whole: Known ratio ``eta_w >= 0``.
        ratio_sub: Known ratio ``eta_s >= 0``.
        model: Model terms.

    Returns:
        ``log det (X' V^-1 X)``; ``-inf`` when the information is singular.

    Raises:
        ValueError: If the layout, a ratio or the model is invalid.

    References:
        [EQ-MEAS-DOE-093], [REF-JONES-NACHTSHEIM-2009].

    """
    info = split_split_plot_information(layout, ratio_whole, ratio_sub, model)
    try:
        return log_det_spd(_tuple_matrix(info))
    except ValueError:
        return -math.inf


@dataclass(frozen=True)
class SplitSplitPlotFit:
    """Generalized-least-squares fit of a three-stratum layout.

    Args:
        coefficients: The fixed-effect estimates ``(X' V^-1 X)^-1 X' V^-1 y``.
        information: The information ``X' V^-1 X`` in units of ``1 / sigma^2``.
        unit_covariance: ``(X' V^-1 X)^-1``; the covariance of the estimates
            is ``sigma^2`` times this matrix.

    References:
        [EQ-MEAS-DOE-094], [REF-JONES-NACHTSHEIM-2009].

    """

    coefficients: tuple[float, ...]
    information: tuple[tuple[float, ...], ...]
    unit_covariance: tuple[tuple[float, ...], ...]


@_equation("EQ-MEAS-DOE-093")
@_equation("EQ-MEAS-DOE-094")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The GLS discussion is for two levels of randomization. No fit for the "
        "implemented whole-plot, subplot and within-subplot covariance was "
        "found."
    ),
)
@_scientific_method(
    "uncertis.split_split_plot_gls", operation="measurement.design.gls_fixed_effects"
)
def split_split_plot_gls(
    layout: Layout,
    responses: Responses,
    ratio_whole: float,
    ratio_sub: float,
    model: str = "interactions",
) -> SplitSplitPlotFit:
    """Fit the fixed effects of a three-stratum layout by GLS.

    Args:
        layout: Whole plots of subplots of runs of factor levels.
        responses: One response per run, in the shape of ``layout``.
        ratio_whole: Known ratio ``eta_w >= 0``.
        ratio_sub: Known ratio ``eta_s >= 0``.
        model: Model terms.

    Returns:
        The estimates and the unit-variance covariance.

    Raises:
        ValueError: If the layout, the responses, a ratio or the model is
            invalid, or the information is singular.

    References:
        [EQ-MEAS-DOE-094], [EQ-MEAS-DOE-093], [REF-JONES-NACHTSHEIM-2009].

    """
    _check_model(model)
    _check_layout(layout)
    eta_w = _check_ratio(ratio_whole, "ratio_whole")
    eta_s = _check_ratio(ratio_sub, "ratio_sub")
    if len(responses) != len(layout) or any(
        len(r_plot) != len(plot) for r_plot, plot in zip(responses, layout, strict=True)
    ):
        raise ValueError("responses must have the shape of layout")
    for r_plot, plot in zip(responses, layout, strict=True):
        for r_sub, sub in zip(r_plot, plot, strict=True):
            if len(r_sub) != len(sub):
                raise ValueError("responses must have the shape of layout")
            for y in r_sub:
                require_finite_real(y, name="response")
    info, rhs = _three_stratum_sums(layout, responses, eta_w, eta_s, model)
    info_t = _tuple_matrix(info)
    beta = solve_spd(info_t, tuple(rhs))
    cov = inverse_spd(info_t)
    return SplitSplitPlotFit(
        coefficients=tuple(beta),
        information=info_t,
        unit_covariance=_tuple_matrix(cov),
    )


@dataclass(frozen=True)
class ThreeStratumMeanSquares:
    """Expected mean squares of the balanced three-way factorial layout.

    The layout has ``a`` levels of a whole-plot factor A with ``n``
    replicate whole plots each, ``s`` subplots per whole plot carrying the
    levels of B and ``r`` runs per subplot carrying the levels of C.

    Args:
        df_whole: Degrees of freedom of the whole-plot error, ``a (n - 1)``.
        df_sub: Degrees of freedom of the subplot error,
            ``a (n - 1)(s - 1)``.
        df_run: Degrees of freedom of the run error, ``a (n - 1) s (r - 1)``.
        ems_whole: Expected mean square of the whole-plot error,
            ``sigma^2 (1 + r eta_s + s r eta_w)``.
        ems_sub: Expected mean square of the subplot error,
            ``sigma^2 (1 + r eta_s)``.
        ems_run: Expected mean square of the run error, ``sigma^2``.
        ems_a: Expected mean square of the main effect of A.
        ems_b: Expected mean square of the main effect of B.
        ems_c: Expected mean square of the main effect of C.

    References:
        [EQ-MEAS-DOE-095], [REF-JONES-NACHTSHEIM-2009].

    """

    df_whole: int
    df_sub: int
    df_run: int
    ems_whole: float
    ems_sub: float
    ems_run: float
    ems_a: float
    ems_b: float
    ems_c: float


@_equation("EQ-MEAS-DOE-095")
def _spread(effects: Sequence[float] | None, count: int, name: str) -> float:
    """Return the sum of squared deviations of the effects from their mean.

    Args:
        effects: Effect of each level, or ``None`` for no effect.
        count: Required number of levels.
        name: Name used in the message.

    Returns:
        ``sum (e_i - mean e)^2``.

    Raises:
        ValueError: If the number of effects differs from ``count``.

    References:
        [EQ-MEAS-DOE-095].

    """
    if effects is None:
        return 0.0
    if len(effects) != count:
        raise ValueError(f"{name} needs {count} effects")
    values = [require_finite_real(e, name=name) for e in effects]
    mean = math.fsum(values) / count
    return math.fsum((v - mean) ** 2 for v in values)


@_equation("EQ-MEAS-DOE-095")
@_source(
    "REF-JONES-NACHTSHEIM-2009",
    where=None,
    review="pending",
    relation="background",
    note=(
        "Table 11 gives two-stratum expected mean squares. It does not supply "
        "the expected mean squares for three nested randomization strata "
        "computed here."
    ),
)
@_scientific_method(
    "uncertis.balanced_three_stratum_mean_squares",
    operation="measurement.design.expected_mean_squares",
)
def balanced_three_stratum_mean_squares(
    n_a: int,
    replicates: int,
    n_sub: int,
    n_run: int,
    *,
    sigma2: float = 1.0,
    ratio_whole: float = 0.0,
    ratio_sub: float = 0.0,
    effects_a: Sequence[float] | None = None,
    effects_b: Sequence[float] | None = None,
    effects_c: Sequence[float] | None = None,
) -> ThreeStratumMeanSquares:
    """Return the expected mean squares of the balanced three-way layout.

    With ``a = n_a``, ``n = replicates``, ``s = n_sub`` and ``r = n_run``
    the error strata have the expected mean squares
    ``sigma^2 (1 + r eta_s + s r eta_w)``, ``sigma^2 (1 + r eta_s)`` and
    ``sigma^2``, and a main-effect contrast adds the noncentrality
    ``(n s r / (a - 1)) sum_i (alpha_i - mean alpha)^2`` for A,
    ``(a n r / (s - 1)) sum (beta_j - mean beta)^2`` for B and
    ``(a n s / (r - 1)) sum (gamma_l - mean gamma)^2`` for C to the mean
    square of its own stratum [EQ-MEAS-DOE-095].

    Args:
        n_a: Number of levels of the whole-plot factor, at least 2.
        replicates: Whole plots per level of A, at least 2.
        n_sub: Subplots per whole plot (levels of B), at least 2.
        n_run: Runs per subplot (levels of C), at least 2.
        sigma2: Run-error variance ``sigma^2 > 0``.
        ratio_whole: Whole-plot ratio ``eta_w >= 0``.
        ratio_sub: Subplot ratio ``eta_s >= 0``.
        effects_a: Effect of each level of A, or ``None`` for zero.
        effects_b: Effect of each level of B, or ``None``.
        effects_c: Effect of each level of C, or ``None``.

    Returns:
        The degrees of freedom and the expected mean squares.

    Raises:
        ValueError: If a count, the variance or a ratio is invalid or an
            effect list has the wrong length.

    References:
        [EQ-MEAS-DOE-095], [REF-JONES-NACHTSHEIM-2009].

    """
    a = _positive_int(n_a, "n_a", 2)
    n = _positive_int(replicates, "replicates", 2)
    s = _positive_int(n_sub, "n_sub", 2)
    r = _positive_int(n_run, "n_run", 2)
    var = require_finite_real(sigma2, name="sigma2")
    if var <= 0.0:
        raise ValueError("sigma2 must be positive")
    eta_w = _check_ratio(ratio_whole, "ratio_whole")
    eta_s = _check_ratio(ratio_sub, "ratio_sub")
    whole = var * (1.0 + r * eta_s + s * r * eta_w)
    sub = var * (1.0 + r * eta_s)
    run = var
    return ThreeStratumMeanSquares(
        df_whole=a * (n - 1),
        df_sub=a * (n - 1) * (s - 1),
        df_run=a * (n - 1) * s * (r - 1),
        ems_whole=whole,
        ems_sub=sub,
        ems_run=run,
        ems_a=whole + n * s * r * _spread(effects_a, a, "effects_a") / (a - 1),
        ems_b=sub + a * n * r * _spread(effects_b, s, "effects_b") / (s - 1),
        ems_c=run + a * n * s * _spread(effects_c, r, "effects_c") / (r - 1),
    )
