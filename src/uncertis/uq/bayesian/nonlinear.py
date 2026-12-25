"""Nonlinear Bayesian propagation of an output posterior.

Each input ``X_i`` of ``Y = f(X_1, ..., X_m)`` carries the posterior of a
mean of normal readings under a scale prior
(:mod:`uncertis.uq.bayesian.scale_priors`), the inputs being independent.
The law of ``Y`` has no closed form for a nonlinear ``f``; this module
computes it by two routes that share nothing but the input posteriors:

* an **exact quadrature** for one or two inputs. Each input is placed on the
  grid ``x = xbar + s sinh(w)``; Gauss-Legendre panels in ``w`` weigh the
  posterior density, giving the mean and standard deviation of ``Y`` as
  finite sums, and a grid of cells of exact posterior mass gives a
  piecewise-linear distribution function of ``Y`` and its shortest coverage
  interval [EQ-MEAS-GUM-063], [EQ-MEAS-GUM-064];
* **sampling** from the input posteriors, with batch Monte Carlo standard
  errors for the mean, the standard deviation and the ends of the shortest
  interval [EQ-MEAS-GUM-065].

For a linear ``f`` the quadrature moments equal the linear propagation of the
posterior moments. A seeded simulation of the frequentist coverage of the
interval for a fixed truth is :func:`coverage_study`. Moments of ``Y`` are
reported only when every input has a finite posterior variance; a nonlinear
``f`` can still make them infinite, which the quadrature cannot detect.

References:
    [EQ-MEAS-GUM-063], [EQ-MEAS-GUM-064], [EQ-MEAS-GUM-065],
    [EQ-MEAS-GUM-061].

"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import (
    RandomStream,
    require_finite_real,
    resolve_stream,
)
from uncertis.core._checks import integer_at_least, known_number
from uncertis.uq.bayesian.scale_priors import (
    ScaleMixturePosterior,
    ScalePrior,
    gauss_legendre_rule,
    scale_prior_posterior,
)

__all__ = [
    "CoverageStudy",
    "OutputPosterior",
    "PiecewiseLinearCdf",
    "SampledOutput",
    "coverage_study",
    "propagate_quadrature",
    "propagate_sampling",
    "shortest_interval",
]

_W_MAX = 50.0
_W_STEP = 0.5
_BATCHES = 20
_SCAN_POINTS = 2000


class PiecewiseLinearCdf:
    """Distribution function that is linear between breakpoints.

    Built from cells ``(low, high, mass)`` whose mass is spread uniformly
    over ``[low, high]`` (a cell with ``low == high`` is a point mass).

    References:
        [EQ-MEAS-GUM-064].

    """

    @_equation("EQ-MEAS-GUM-064")
    def __init__(self, cells: Sequence[tuple[float, float, float]]) -> None:
        """Build the distribution function from cells, normalised to one.

        Args:
            cells: Triples ``(low, high, mass)`` with ``low <= high`` and a
                positive total mass.

        Raises:
            ValueError: If no cell has positive mass or a cell is invalid.

        Equation:
            [EQ-MEAS-GUM-064].

        References:
            [EQ-MEAS-GUM-064].

        """
        total = math.fsum(m for _, _, m in cells)
        if not total > 0.0:
            raise ValueError("the cells carry no mass")
        events: dict[float, list[float]] = {}
        for low, high, mass in cells:
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError("each cell must have finite ends with low <= high")
            if mass <= 0.0:
                continue
            m = mass / total
            if high - low <= 1e-14 * max(1.0, abs(low), abs(high)):
                events.setdefault(0.5 * (low + high), [0.0, 0.0])[1] += m
            else:
                slope = m / (high - low)
                events.setdefault(low, [0.0, 0.0])[0] += slope
                events.setdefault(high, [0.0, 0.0])[0] -= slope
        ys = sorted(events)
        slope = 0.0
        level = 0.0
        after: list[float] = []
        before: list[float] = []
        slopes: list[float] = []
        for k, y in enumerate(ys):
            if k > 0:
                level += slope * (y - ys[k - 1])
            before.append(level)
            slope += events[y][0]
            level += events[y][1]
            after.append(level)
            slopes.append(slope)
        scale = after[-1]
        self._ys = tuple(ys)
        self._after = tuple(min(1.0, a / scale) for a in after)
        self._before = tuple(min(1.0, b / scale) for b in before)
        self._slopes = tuple(s / scale for s in slopes)

    @property
    @_equation("EQ-MEAS-GUM-064")
    def support(self) -> tuple[float, float]:
        """Return the smallest and the largest breakpoint.

        Returns:
            ``(low, high)``.

        References:
            [EQ-MEAS-GUM-064]. No mathematical equation is evaluated.

        """
        return self._ys[0], self._ys[-1]

    @_equation("EQ-MEAS-GUM-064")
    def cdf(self, y: float) -> float:
        """Return the distribution function at ``y``.

        Args:
            y: Point.

        Returns:
            ``P(Y <= y)``, right-continuous.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-GUM-064].

        """
        known_number(y, "y")
        if y < self._ys[0]:
            return 0.0
        k = bisect.bisect_right(self._ys, y) - 1
        if k >= len(self._ys) - 1:
            return 1.0
        return min(1.0, self._after[k] + self._slopes[k] * (y - self._ys[k]))

    @_equation("EQ-MEAS-GUM-064")
    @_scientific_method(
        "uncertis.piecewise_linear_cdf.quantile",
        operation="uq.distribution.inverse_cdf_evaluation",
    )
    def quantile(self, p: float) -> float:
        """Return the smallest ``y`` with ``cdf(y) >= p``.

        Args:
            p: Probability in ``[0, 1]``.

        Returns:
            The quantile.

        Raises:
            ValueError: If ``p`` is outside ``[0, 1]``.

        References:
            [EQ-MEAS-GUM-064].

        """
        if not 0.0 <= p <= 1.0:
            raise ValueError("probability must lie in [0, 1]")
        k = bisect.bisect_left(self._after, p)
        if k >= len(self._ys):
            return self._ys[-1]
        if k > 0 and p <= self._before[k] and self._slopes[k - 1] > 0.0:
            return self._ys[k - 1] + (p - self._after[k - 1]) / self._slopes[k - 1]
        return self._ys[k]


@_equation("EQ-MEAS-GUM-064")
@_scientific_method(
    "uncertis.shortest_interval", operation="uq.interval.shortest_coverage_interval"
)
def shortest_interval(
    distribution: PiecewiseLinearCdf, probability: float
) -> tuple[float, float]:
    """Return the shortest interval with the given probability.

    The length ``q(a + p) - q(a)`` is scanned over ``a`` in ``[0, 1 - p]`` on
    a grid of 2000 points and refined by golden-section search around the
    best grid point.

    Args:
        distribution: A distribution function.
        probability: Coverage in ``(0, 1)``.

    Returns:
        ``(low, high)``.

    Raises:
        ValueError: If ``probability`` is not strictly between 0 and 1.

    Equation:
        [EQ-MEAS-GUM-064].

    References:
        [EQ-MEAS-GUM-064].

    """
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    room = 1.0 - probability

    def length(a: float) -> float:
        """Return the length of the interval starting at quantile level a.

        Args:
            a: Lower probability level in ``[0, room]``.

        Returns:
            ``q(a + p) - q(a)``.

        References:
            [EQ-MEAS-GUM-064]. No mathematical equation is evaluated.

        """
        return distribution.quantile(a + probability) - distribution.quantile(a)

    grid = [room * i / _SCAN_POINTS for i in range(_SCAN_POINTS + 1)]
    values = [length(a) for a in grid]
    best = min(range(len(grid)), key=values.__getitem__)
    low = grid[max(0, best - 1)]
    high = grid[min(_SCAN_POINTS, best + 1)]
    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    c = high - ratio * (high - low)
    d = low + ratio * (high - low)
    fc, fd = length(c), length(d)
    for _ in range(80):
        if fc < fd:
            high, d, fd = d, c, fc
            c = high - ratio * (high - low)
            fc = length(c)
        else:
            low, c, fc = c, d, fd
            d = low + ratio * (high - low)
            fd = length(d)
    a = 0.5 * (low + high)
    if length(a) > values[best]:
        a = grid[best]
    return distribution.quantile(a), distribution.quantile(a + probability)


@dataclass(frozen=True)
class OutputPosterior:
    """Posterior summary of ``Y = f(X_1, ..., X_m)`` by quadrature.

    Args:
        mean: ``E[Y]``, ``None`` unless every input has a finite variance.
        standard_deviation: ``sd(Y)``, same condition.
        probability: Coverage of the interval.
        interval: Shortest interval with that probability.
        distribution: Piecewise-linear distribution function of ``Y``.
        truncated_mass: Posterior mass of each input beyond the grid.
        nodes: Number of Gauss-Legendre nodes of each input.
        cells: Number of cells of each input.

    References:
        [EQ-MEAS-GUM-063], [EQ-MEAS-GUM-064].

    """

    mean: float | None
    standard_deviation: float | None
    probability: float
    interval: tuple[float, float]
    distribution: PiecewiseLinearCdf
    truncated_mass: tuple[float, ...]
    nodes: tuple[int, ...]
    cells: int


@dataclass(frozen=True)
class SampledOutput:
    """Monte Carlo summary of ``Y`` with batch standard errors.

    Args:
        size: Number of draws.
        mean: Sample mean.
        mean_mcse: Standard error of the mean.
        standard_deviation: Sample standard deviation.
        sd_mcse: Batch standard error of the standard deviation.
        probability: Coverage of the interval.
        interval: Shortest interval of ``ceil(p N)`` consecutive order
            statistics.
        interval_mcse: Batch standard errors of its two ends.

    References:
        [EQ-MEAS-GUM-065].

    """

    size: int
    mean: float
    mean_mcse: float
    standard_deviation: float
    sd_mcse: float
    probability: float
    interval: tuple[float, float]
    interval_mcse: tuple[float, float]


@_equation("EQ-MEAS-GUM-063")
def _tail_extent(post: ScaleMixturePosterior, tolerance: float, second: bool) -> float:
    """Return ``W`` so that the grid ``xbar + s sinh(w)`` covers ``|w| <= W``.

    The weight ``pdf(x) s cosh(w)`` (times ``1 + sinh(w)^2`` when the second
    moment is needed) is followed outward in steps of 0.5 until it falls
    below ``tolerance`` times its value at ``w = 0`` twice in a row.

    Args:
        post: Input posterior.
        tolerance: Relative size of the weight at the end of the grid.
        second: Whether the second moment must be resolved.

    Returns:
        ``W``, at most 50.

    Equation:
        [EQ-MEAS-GUM-063].

    References:
        [EQ-MEAS-GUM-063].

    """
    s = post.scale
    peak = post.pdf(post.mean) * s
    w = _W_STEP
    below = 0
    while w < _W_MAX:
        sh = math.sinh(w)
        value = post.pdf(post.mean + s * sh) * s * math.cosh(w)
        if second:
            value *= 1.0 + sh * sh
        below = below + 1 if value < tolerance * peak else 0
        if below >= 2:
            return w
        w += _W_STEP
    return _W_MAX


@_equation("EQ-MEAS-GUM-063")
def _nodes(
    post: ScaleMixturePosterior, extent: float, panel_width: float, order: int
) -> tuple[list[float], list[float]]:
    """Return the quadrature points and probability weights of an input.

    Args:
        post: Input posterior.
        extent: Half-width ``W`` of the grid in ``w``.
        panel_width: Width in ``w`` of one Gauss-Legendre panel.
        order: Nodes per panel.

    Returns:
        ``(x_j, omega_j)`` with ``omega_j`` the posterior probability weight
        ``G_j s cosh(w_j) pdf(x_j)``.

    Equation:
        [EQ-MEAS-GUM-063].

    References:
        [EQ-MEAS-GUM-063].

    """
    nodes, gl = gauss_legendre_rule(order)
    panels = max(1, math.ceil(2.0 * extent / panel_width))
    width = 2.0 * extent / panels
    xs: list[float] = []
    ws: list[float] = []
    s = post.scale
    for p in range(panels):
        mid = -extent + (p + 0.5) * width
        for z, g in zip(nodes, gl, strict=True):
            w = mid + 0.5 * width * z
            x = post.mean + s * math.sinh(w)
            xs.append(x)
            ws.append(0.5 * width * g * s * math.cosh(w) * post.pdf(x))
    return xs, ws


@_equation("EQ-MEAS-GUM-064")
def _cells(
    post: ScaleMixturePosterior, extent: float, count: int
) -> tuple[list[float], list[float]]:
    """Return the cell edges and the exact posterior mass of each cell.

    Edges are equally spaced in ``w`` on ``[-W, W]``; the masses of the
    upper half are survival-function differences and the lower half is its
    mirror image, which avoids cancellation near probability one.

    Args:
        post: Input posterior.
        extent: Half-width ``W`` of the grid.
        count: Number of cells, made even.

    Returns:
        ``(edges, masses)``.

    Equation:
        [EQ-MEAS-GUM-064].

    References:
        [EQ-MEAS-GUM-064].

    """
    half = max(1, (count + 1) // 2)
    s = post.scale
    edges_up = [post.mean + s * math.sinh(extent * k / half) for k in range(half + 1)]
    sf = [post.survival(x) for x in edges_up]
    up = [sf[k] - sf[k + 1] for k in range(half)]
    edges = [2.0 * post.mean - x for x in reversed(edges_up[1:])] + edges_up
    masses = list(reversed(up)) + up
    return edges, masses


@_equation("EQ-MEAS-GUM-063")
def _check_inputs(
    inputs: Sequence[ScaleMixturePosterior], limit: int | None
) -> tuple[ScaleMixturePosterior, ...]:
    """Validate the list of input posteriors.

    Args:
        inputs: Input posteriors.
        limit: Largest allowed number of inputs, or ``None``.

    Returns:
        The inputs as a tuple.

    Raises:
        ValueError: If the list is empty or longer than ``limit``.

    References:
        [EQ-MEAS-GUM-063]. No mathematical equation is evaluated.

    """
    posts = tuple(inputs)
    if not posts:
        raise ValueError("at least one input posterior is required")
    if limit is not None and len(posts) > limit:
        raise ValueError(f"the quadrature supports at most {limit} inputs")
    return posts


@_equation("EQ-MEAS-GUM-063")
def _value(model: Callable[..., float], *args: float) -> float:
    """Evaluate the model and require a finite number.

    Args:
        model: The measurement function.
        *args: Input values.

    Returns:
        ``model(*args)``.

    Raises:
        ValueError: If the value is not a finite real number.

    References:
        [EQ-MEAS-GUM-063]. No mathematical equation is evaluated.

    """
    return require_finite_real(model(*args), name="model value")


@_equation("EQ-MEAS-GUM-061")
@_equation("EQ-MEAS-GUM-063")
@_equation("EQ-MEAS-GUM-064")
@_scientific_method(
    "uncertis.propagate_quadrature", operation="uq.propagation.posterior_output_summary"
)
def propagate_quadrature(
    model: Callable[..., float],
    inputs: Sequence[ScaleMixturePosterior],
    probability: float = 0.95,
    *,
    cells: int | None = None,
    panel_width: float = 1.0,
    order: int = 12,
    tolerance: float = 1e-18,
    moments: bool = True,
    max_evaluations: int = 4_000_000,
) -> OutputPosterior:
    """Propagate the posteriors of one or two inputs through ``model``.

    The mean and the standard deviation are Gauss-Legendre sums over the
    product of the input grids; the distribution function spreads the exact
    mass of every product cell uniformly between the smallest and the
    largest model value at its corners, so it is first-order accurate in the
    cell width and exact for a model that is monotone in each input up to
    that smoothing [EQ-MEAS-GUM-064]. A nonlinear model with infinite
    moments cannot be detected.

    Args:
        model: Function of ``len(inputs)`` real arguments.
        inputs: One or two independent input posteriors.
        probability: Coverage of the shortest interval, in ``(0, 1)``.
        cells: Cells per input (4000 for one input, 160 for two).
        panel_width: Width in ``w`` of one Gauss-Legendre panel.
        order: Nodes per panel.
        tolerance: Relative weight at the end of each input grid.
        moments: Whether to compute the mean and standard deviation.
        max_evaluations: Largest number of model evaluations allowed.

    Returns:
        The output summary.

    Raises:
        ValueError: If there are more than two inputs, the evaluation count
            would exceed ``max_evaluations`` or the model is not finite.

    Equation:
        [EQ-MEAS-GUM-063], [EQ-MEAS-GUM-064].

    References:
        [EQ-MEAS-GUM-061].

    """
    if cells is not None:
        integer_at_least(cells, "cells", 0)
    known_number(panel_width, "panel_width")
    integer_at_least(order, "order", 0)
    known_number(tolerance, "tolerance")
    integer_at_least(max_evaluations, "max_evaluations", 0)
    posts = _check_inputs(inputs, 2)
    finite_variance = all(p.standard_deviation is not None for p in posts)
    want = moments and finite_variance
    extents = [_tail_extent(p, tolerance, want) for p in posts]
    m = cells if cells is not None else (4000 if len(posts) == 1 else 160)
    if m < 2:
        raise ValueError("cells must be at least 2")
    grids = [
        _nodes(p, e, panel_width, order) if want else ([], [])
        for p, e in zip(posts, extents, strict=True)
    ]
    count = 1
    for xs, _ in grids:
        count *= max(1, len(xs))
    if want and count > max_evaluations:
        raise ValueError("too many model evaluations; lower order or tolerance")
    mean: float | None = None
    sd: float | None = None
    if want:
        masses = [math.fsum(ws) for _, ws in grids]
        total = math.prod(masses)
        if len(posts) == 1:
            values = [_value(model, x) for x in grids[0][0]]
            weights = grids[0][1]
        else:
            values = []
            weights = []
            for x1, w1 in zip(*grids[0], strict=True):
                for x2, w2 in zip(*grids[1], strict=True):
                    values.append(_value(model, x1, x2))
                    weights.append(w1 * w2)
        mean = math.fsum(v * w for v, w in zip(values, weights, strict=True)) / total
        var = (
            math.fsum(w * (v - mean) ** 2 for v, w in zip(values, weights, strict=True))
            / total
        )
        sd = math.sqrt(var)
    edge_sets = [_cells(p, e, m) for p, e in zip(posts, extents, strict=True)]
    cell_list: list[tuple[float, float, float]] = []
    if len(posts) == 1:
        edges, mass = edge_sets[0]
        ys = [_value(model, x) for x in edges]
        for k, mk in enumerate(mass):
            cell_list.append((min(ys[k], ys[k + 1]), max(ys[k], ys[k + 1]), mk))
    else:
        (e1, m1), (e2, m2) = edge_sets
        table = [[_value(model, a, b) for b in e2] for a in e1]
        for i, mi in enumerate(m1):
            for j, mj in enumerate(m2):
                corners = (
                    table[i][j],
                    table[i + 1][j],
                    table[i][j + 1],
                    table[i + 1][j + 1],
                )
                cell_list.append((min(corners), max(corners), mi * mj))
    distribution = PiecewiseLinearCdf(cell_list)
    interval = shortest_interval(distribution, probability)
    truncated = tuple(
        max(0.0, 1.0 - math.fsum(mass_k for mass_k in edge_sets[i][1]))
        for i in range(len(posts))
    )
    return OutputPosterior(
        mean,
        sd,
        probability,
        interval,
        distribution,
        truncated,
        tuple(len(g[0]) for g in grids),
        len(edge_sets[0][1]),
    )


@_equation("EQ-MEAS-GUM-065")
def _batch_se(values: Sequence[float]) -> float:
    """Return the standard error of the mean of batch estimates.

    Args:
        values: At least two batch estimates.

    Returns:
        ``stdev(values) / sqrt(len(values))``.

    Equation:
        [EQ-MEAS-GUM-065].

    References:
        [EQ-MEAS-GUM-065].

    """
    b = len(values)
    centre = math.fsum(values) / b
    return math.sqrt(math.fsum((v - centre) ** 2 for v in values) / (b - 1) / b)


@_equation("EQ-MEAS-GUM-065")
def _shortest_of_draws(
    ordered: Sequence[float], probability: float
) -> tuple[float, float]:
    """Return the shortest window of ``ceil(p N)`` sorted draws.

    Args:
        ordered: Sorted draws.
        probability: Coverage in ``(0, 1)``.

    Returns:
        ``(low, high)``.

    Equation:
        [EQ-MEAS-GUM-065].

    References:
        [EQ-MEAS-GUM-065].

    """
    n = len(ordered)
    width = max(1, math.ceil(probability * n))
    best = min(range(n - width + 1), key=lambda i: ordered[i + width - 1] - ordered[i])
    return ordered[best], ordered[best + width - 1]


@_equation("EQ-MEAS-GUM-061")
@_equation("EQ-MEAS-GUM-065")
@_scientific_method(
    "uncertis.propagate_sampling", operation="uq.propagation.posterior_output_summary"
)
def propagate_sampling(
    model: Callable[..., float],
    inputs: Sequence[ScaleMixturePosterior],
    size: int,
    seed: int | RandomStream,
    probability: float = 0.95,
) -> SampledOutput:
    """Propagate input posteriors through ``model`` by sampling.

    Args:
        model: Function of ``len(inputs)`` real arguments.
        inputs: Independent input posteriors (any number).
        size: Number of draws, at least 400.
        seed: Root seed or stream.
        probability: Coverage of the shortest interval.

    Returns:
        The sampled summary; standard errors are batch standard errors from
        20 equal batches.

    Raises:
        ValueError: If ``size < 400`` or ``probability`` is not in ``(0, 1)``.

    Equation:
        [EQ-MEAS-GUM-065].

    References:
        [EQ-MEAS-GUM-061].

    """
    posts = _check_inputs(inputs, None)
    if isinstance(size, bool) or not isinstance(size, int) or size < 400:
        raise ValueError("size must be an integer of at least 400")
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    root = resolve_stream(seed)
    draws = [p.sample(size, root.child("input", i)) for i, p in enumerate(posts)]
    ys = [_value(model, *row) for row in zip(*draws, strict=True)]
    n = len(ys)
    mean = math.fsum(ys) / n
    sd = math.sqrt(math.fsum((y - mean) ** 2 for y in ys) / (n - 1))
    interval = _shortest_of_draws(sorted(ys), probability)
    per = n // _BATCHES
    sds: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for b in range(_BATCHES):
        chunk = ys[b * per : (b + 1) * per]
        cm = math.fsum(chunk) / per
        sds.append(math.sqrt(math.fsum((y - cm) ** 2 for y in chunk) / (per - 1)))
        lo, hi = _shortest_of_draws(sorted(chunk), probability)
        lows.append(lo)
        highs.append(hi)
    return SampledOutput(
        n,
        mean,
        sd / math.sqrt(n),
        sd,
        _batch_se(sds),
        probability,
        interval,
        (_batch_se(lows), _batch_se(highs)),
    )


@dataclass(frozen=True)
class CoverageStudy:
    """Frequentist coverage of the shortest interval for a fixed truth.

    Args:
        replications: Number of simulated data sets.
        probability: Nominal coverage.
        truth: ``f`` at the true input means.
        coverage: Fraction of intervals that contain the truth.
        mcse: ``sqrt(c (1 - c) / R)``.
        mean_width: Mean length of the intervals.

    References:
        [EQ-MEAS-GUM-065].

    """

    replications: int
    probability: float
    truth: float
    coverage: float
    mcse: float
    mean_width: float


@_equation("EQ-MEAS-GUM-063")
@_equation("EQ-MEAS-GUM-065")
@_scientific_method(
    "uncertis.nonlinear.coverage_study", operation="uq.bayesian.interval_coverage_study"
)
def coverage_study(
    model: Callable[..., float],
    true_means: Sequence[float],
    true_sds: Sequence[float],
    counts: Sequence[int],
    priors: Sequence[ScalePrior],
    replications: int,
    seed: int | RandomStream,
    probability: float = 0.95,
    *,
    cells: int = 400,
    panel_width: float = 1.0,
    order: int = 10,
    tolerance: float = 1e-12,
) -> CoverageStudy:
    """Simulate how often the shortest interval contains ``f(truth)``.

    For each replication, ``counts[i]`` readings of input ``i`` are drawn
    from ``N(true_means[i], true_sds[i]^2)``, the posteriors are formed under
    ``priors[i]`` and the shortest interval is computed by quadrature
    without the moments. The coverage is a diagnostic of the prior and the
    model for that truth, not a guarantee.

    Args:
        model: Function of one or two arguments.
        true_means: True input means.
        true_sds: True input standard deviations.
        counts: Number of readings per input, at least 2.
        priors: Scale prior per input.
        replications: Number of simulated data sets, at least 2.
        seed: Root seed or stream.
        probability: Nominal coverage.
        cells: Cells per input for the quadrature.
        panel_width: Panel width of the inner quadrature.
        order: Nodes per panel of the inner quadrature.
        tolerance: Grid tolerance of the quadrature.

    Returns:
        The coverage with its Monte Carlo standard error.

    Raises:
        ValueError: If the sequences differ in length or ``replications < 2``.

    Equation:
        [EQ-MEAS-GUM-065].

    References:
        [EQ-MEAS-GUM-063].

    """
    k = len(true_means)
    if not (len(true_sds) == len(counts) == len(priors) == k) or k == 0:
        raise ValueError("the sequences must have equal, non-zero length")
    if isinstance(replications, bool) or replications < 2:
        raise ValueError("replications must be at least 2")
    root = resolve_stream(seed)
    truth = _value(
        model, *[require_finite_real(v, name="true mean") for v in true_means]
    )
    hits = 0
    widths: list[float] = []
    for r in range(replications):
        posts = []
        for i in range(k):
            gen = root.child("coverage", r, i).generator()
            readings = [gen.gauss(true_means[i], true_sds[i]) for _ in range(counts[i])]
            posts.append(
                scale_prior_posterior(
                    readings, priors[i], panel_width=panel_width, order=16
                )
            )
        out = propagate_quadrature(
            model,
            posts,
            probability,
            cells=cells,
            panel_width=panel_width,
            order=order,
            tolerance=tolerance,
            moments=False,
        )
        low, high = out.interval
        hits += int(low <= truth <= high)
        widths.append(high - low)
    c = hits / replications
    return CoverageStudy(
        replications,
        probability,
        truth,
        c,
        math.sqrt(c * (1.0 - c) / replications),
        math.fsum(widths) / replications,
    )
