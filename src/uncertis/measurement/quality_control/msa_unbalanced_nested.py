"""Variance components of unbalanced two-stage and three-stage nested studies.

Two layouts with any number of readings per cell:

- **two-stage**: ``y_ij = mu + A_i + e_ij``, group ``i`` (an operator, a
  batch or a day) read ``n_i`` times;
- **three-stage**: ``y_ijk = mu + A_i + B_ij + e_ijk``, group ``i`` holding
  cells ``j`` (parts nested in operators) read ``n_ij`` times.

The variance components are estimated by restricted maximum likelihood,
derived here: the restricted likelihood of the nested covariance is
maximised over the log variances by Fisher scoring with the expected REML
information; components whose maximum lies on the boundary are fixed at zero
and reported. Wald intervals are computed on the log scale from the inverse
information. A seeded study of bias and coverage is included.

Every interval is a large-sample statement and no interval is exact except
where a test says so (the repeatability of a balanced layout).

References:
    [EQ-MEAS-MSA-040], [EQ-MEAS-MSA-041], [EQ-MEAS-MSA-042],
    [REF-PATTERSON-THOMPSON-1971], [REF-SEARLE-CASELLA-MCCULLOCH-1992].

"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.quality_control._shared import wald as _wald
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.distributions import Normal

__all__ = [
    "NestedRemlFit",
    "NestedRemlStudy",
    "fit_nested_reml",
    "nested_reml_study",
    "nested_restricted_loglik",
    "nested_score_information",
]

_NORMAL = Normal(0.0, 1.0)
_FLOOR = 1e-9
_MAX_ITER = 300
_TOL = 1e-11

Layout = list[list[list[float]]]


@_equation("EQ-MEAS-MSA-042")
def _level(level: float) -> float:
    """Validate a coverage probability strictly inside ``(0, 1)``.

    Args:
        level: Coverage probability.

    Returns:
        ``level`` as a float.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1.

    References:
        [EQ-MEAS-MSA-042]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return p


@_equation("EQ-MEAS-MSA-040")
def _layout(
    y: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
) -> tuple[Layout, int]:
    """Normalise a two-stage or three-stage array to groups of cells.

    A two-stage array ``y[i][k]`` becomes one cell per group; a three-stage
    array ``y[i][j][k]`` is kept. The depth is read from the first reading.

    Args:
        y: Readings, two or three levels deep, ragged allowed.

    Returns:
        The groups of cells and the number of stages (2 or 3).

    Raises:
        ValueError: If the nesting is mixed, a cell is empty, a reading is
            not finite, fewer than two groups are given, no cell has two
            readings, or (three stages) no group has two cells.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    if len(y) < 2:
        raise ValueError("a nested study needs at least two groups")
    first = y[0]
    if len(first) == 0:
        raise ValueError("every group needs at least one reading")
    three = isinstance(first[0], (list, tuple))
    groups: Layout = []
    for group in y:
        if len(group) == 0:
            raise ValueError("every group needs at least one reading")
        if three:
            cells = []
            for cell in group:
                if not isinstance(cell, (list, tuple)) or len(cell) == 0:
                    raise ValueError("every cell needs at least one reading")
                cells.append([require_finite_real(v, name="reading") for v in cell])
        else:
            if any(isinstance(v, (list, tuple)) for v in group):
                raise ValueError("the nesting depth must be the same everywhere")
            cells = [[require_finite_real(v, name="reading") for v in group]]
        groups.append(cells)
    if not any(len(c) >= 2 for g in groups for c in g):
        raise ValueError("at least one cell needs two readings")
    if three and not any(len(g) >= 2 for g in groups):
        raise ValueError("at least one group needs two cells")
    return groups, (3 if three else 2)


@_equation("EQ-MEAS-MSA-040")
def _names(stages: int) -> tuple[str, ...]:
    """Return the component names from the top stage down.

    Args:
        stages: 2 or 3.

    Returns:
        ``("group", "repeatability")`` or
        ``("group", "cell", "repeatability")``.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    return (
        ("group", "repeatability")
        if stages == 2
        else (
            "group",
            "cell",
            "repeatability",
        )
    )


@_equation("EQ-MEAS-MSA-040")
def _abc(variances: Sequence[float], stages: int) -> tuple[float, float, float]:
    """Map the ordered variances to ``(a, b, g)`` of the closed form.

    ``a`` is the repeatability, ``b`` the variance shared by the readings of
    a cell and ``g`` the variance shared by a whole group. In a two-stage
    layout the group is the cell, so ``b`` carries the group variance and
    ``g`` is zero.

    Args:
        variances: Variances in the order of :func:`_names`.
        stages: 2 or 3.

    Returns:
        ``(a, b, g)``.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    if stages == 2:
        return variances[1], variances[0], 0.0
    return variances[2], variances[1], variances[0]


@_equation("EQ-MEAS-MSA-040")
@_source(
    "REF-PATTERSON-THOMPSON-1971",
    where="Section 3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
@_scientific_method(
    "uncertis.nested_restricted_loglik", operation="stats.likelihood.restricted_loglik"
)
def nested_restricted_loglik(
    y: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    variances: Sequence[float],
) -> float:
    """Return the restricted log-likelihood of a nested layout.

    The restricted likelihood is the likelihood integrated over the general
    mean with a flat prior,
    ``-(N-1)/2 log(2 pi) - log|V|/2 - log(1'V^-1 1)/2 - r'V^-1 r/2`` with
    ``r = y - mu_hat 1``. It is evaluated in closed form group by group
    (matrix determinant lemma and the inverse of a compound-symmetric
    block), without forming ``V``.

    Args:
        y: ``y[i][k]`` (two-stage) or ``y[i][j][k]`` (three-stage), unequal
            sizes allowed.
        variances: ``(sigma_A^2, sigma_e^2)`` or
            ``(sigma_A^2, sigma_B^2, sigma_e^2)``; the repeatability must be
            positive, the others non-negative.

    Returns:
        The restricted log-likelihood.

    Raises:
        ValueError: If the layout or the variances are invalid.

    Equation:
        [EQ-MEAS-MSA-040].

    References:
        [REF-PATTERSON-THOMPSON-1971, Section 3] (named, not read for this record).

    """
    groups, stages = _layout(y)
    return _loglik(groups, _check_variances(variances, stages), stages)


@_equation("EQ-MEAS-MSA-040")
def _check_variances(variances: Sequence[float], stages: int) -> list[float]:
    """Validate the variance vector of a layout.

    Args:
        variances: Candidate variances.
        stages: 2 or 3.

    Returns:
        The variances as floats.

    Raises:
        ValueError: If the length is wrong, a variance is negative or the
            repeatability is not positive.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    if len(variances) != stages:
        raise ValueError(f"{stages} variances are required")
    v = [require_finite_real(x, name="variance") for x in variances]
    if any(x < 0.0 for x in v) or v[-1] <= 0.0:
        raise ValueError("variances must be non-negative, repeatability positive")
    return v


@_equation("EQ-MEAS-MSA-040")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _loglik(groups: Layout, variances: Sequence[float], stages: int) -> float:
    """Evaluate the closed-form restricted log-likelihood.

    Args:
        groups: Groups of cells of readings.
        variances: Variances in the order of :func:`_names`.
        stages: 2 or 3.

    Returns:
        The restricted log-likelihood.

    Equation:
        [EQ-MEAS-MSA-040].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    a, b, g = _abc(variances, stages)
    n_total = 0
    logdet = 0.0
    s_sum = 0.0
    t_sum = 0.0
    yvy = 0.0
    for cells in groups:
        q = 0.0
        tau = 0.0
        quad = 0.0
        for cell in cells:
            n = len(cell)
            n_total += n
            s = math.fsum(cell)
            raw = math.fsum(v * v for v in cell)
            d = a + n * b
            logdet += (n - 1) * math.log(a) + math.log(d)
            q += n / d
            tau += s / d
            quad += (raw - b * s * s / d) / a
        h = 1.0 + g * q
        logdet += math.log(h)
        s_sum += q / h
        t_sum += tau / h
        yvy += quad - g * tau * tau / h
    mu = t_sum / s_sum
    rvr = yvy - mu * mu * s_sum
    return -0.5 * (n_total - 1) * math.log(2.0 * math.pi) - 0.5 * (
        logdet + math.log(s_sum) + rvr
    )


@_equation("EQ-MEAS-MSA-041")
def _units(cells: list[list[float]], stages: int) -> list[list[list[int]]]:
    """Return the index sets (units) of every component inside one group.

    Args:
        cells: The cells of one group.
        stages: 2 or 3.

    Returns:
        For each component in the order of :func:`_names` the list of units,
        each a list of positions of the readings in the group.

    References:
        [EQ-MEAS-MSA-041]. No mathematical equation is evaluated.

    """
    pos = 0
    cell_units: list[list[int]] = []
    for cell in cells:
        cell_units.append(list(range(pos, pos + len(cell))))
        pos += len(cell)
    singles = [[i] for i in range(pos)]
    if stages == 2:
        return [cell_units, singles]
    return [[list(range(pos))], cell_units, singles]


@_equation("EQ-MEAS-MSA-041")
def _group_blocks(
    cells: list[list[float]], variances: Sequence[float], stages: int
) -> tuple[list[list[list[int]]], list[list[float]], list[float]]:
    """Return the units, the inverse covariance block and the readings.

    Args:
        cells: The cells of one group.
        variances: Variances in the order of :func:`_names`.
        stages: 2 or 3.

    Returns:
        The units of each component, ``V_i^-1`` and the flattened readings.

    Raises:
        ValueError: If the block is not positive definite.

    References:
        [EQ-MEAS-MSA-041]. No mathematical equation is evaluated.

    """
    units = _units(cells, stages)
    flat = [v for cell in cells for v in cell]
    n = len(flat)
    cov = [[0.0] * n for _ in range(n)]
    for var, comp in zip(variances, units, strict=True):
        if var == 0.0:
            continue
        for unit in comp:
            for r in unit:
                row = cov[r]
                for c in unit:
                    row[c] += var
    inv = inverse_spd(tuple(tuple(row) for row in cov))
    return units, [list(row) for row in inv], flat


@_equation("EQ-MEAS-MSA-041")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_score_information", operation="stats.likelihood.score_information"
)
def nested_score_information(
    y: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    variances: Sequence[float],
) -> tuple[list[float], list[list[float]]]:
    """Return the REML score and expected information of the variances.

    With ``P = V^-1 - V^-1 1 (1'V^-1 1)^-1 1'V^-1`` and ``K_k`` the
    covariance pattern of component ``k``, the score is
    ``(y'P K_k P y - tr(P K_k)) / 2`` and the expected information
    ``tr(P K_k P K_l) / 2``, both with respect to the variances (not their
    logs). They are evaluated by the units of each component with the
    inverse of one group block at a time.

    Args:
        y: ``y[i][k]`` (two-stage) or ``y[i][j][k]`` (three-stage).
        variances: ``(sigma_A^2, sigma_e^2)`` or
            ``(sigma_A^2, sigma_B^2, sigma_e^2)``.

    Returns:
        The score vector and the information matrix.

    Raises:
        ValueError: If the layout or the variances are invalid.

    Equation:
        [EQ-MEAS-MSA-041].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    groups, stages = _layout(y)
    return _score_information(groups, _check_variances(variances, stages), stages)


@_equation("EQ-MEAS-MSA-041")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _score_information(
    groups: Layout, variances: Sequence[float], stages: int
) -> tuple[list[float], list[list[float]]]:
    """Compute the REML score and expected information (see the public one).

    Args:
        groups: Groups of cells of readings.
        variances: Variances in the order of :func:`_names`.
        stages: 2 or 3.

    Returns:
        The score vector and the information matrix.

    Equation:
        [EQ-MEAS-MSA-041].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    k_n = stages
    blocks = []
    s_sum = 0.0
    t_sum = 0.0
    for cells in groups:
        units, inv, flat = _group_blocks(cells, variances, stages)
        w = [math.fsum(row) for row in inv]
        s_sum += math.fsum(w)
        t_sum += math.fsum(wi * yi for wi, yi in zip(w, flat, strict=True))
        blocks.append((units, inv, flat, w))
    mu = t_sum / s_sum
    t1 = [[0.0] * k_n for _ in range(k_n)]
    t2 = [[0.0] * k_n for _ in range(k_n)]
    t3 = [0.0] * k_n
    tr_q = [0.0] * k_n
    quad = [0.0] * k_n
    for units, inv, flat, w in blocks:
        n = len(flat)
        z = [math.fsum(inv[r][c] * (flat[c] - mu) for c in range(n)) for r in range(n)]
        wu = [[math.fsum(w[r] for r in u) for u in comp] for comp in units]
        zu = [[math.fsum(z[r] for r in u) for u in comp] for comp in units]
        # R[k][u][s] = sum_{t in u} inv[t][s]; M[k][l][u][v] = 1_u' Q 1_v
        mats = []
        for comp_k in units:
            rows = [[math.fsum(inv[t][s] for t in u) for s in range(n)] for u in comp_k]
            mats.append(rows)
        for k in range(k_n):
            tr_q[k] += math.fsum(
                math.fsum(mats[k][iu][r] for r in u) for iu, u in enumerate(units[k])
            )
            quad[k] += math.fsum(x * x for x in zu[k])
            t3[k] += math.fsum(x * x for x in wu[k])
            for lc in range(k, k_n):
                m_kl = [
                    [math.fsum(mats[k][iu][r] for r in v) for v in units[lc]]
                    for iu in range(len(units[k]))
                ]
                t1[k][lc] += math.fsum(x * x for row in m_kl for x in row)
                t2[k][lc] += math.fsum(
                    wu[k][iu] * m_kl[iu][iv] * wu[lc][iv]
                    for iu in range(len(units[k]))
                    for iv in range(len(units[lc]))
                )
    score = [0.5 * (quad[k] - (tr_q[k] - t3[k] / s_sum)) for k in range(k_n)]
    info = [[0.0] * k_n for _ in range(k_n)]
    for k in range(k_n):
        for lc in range(k, k_n):
            val = 0.5 * (
                t1[k][lc] - 2.0 * t2[k][lc] / s_sum + t3[k] * t3[lc] / s_sum**2
            )
            info[k][lc] = info[lc][k] = val
    return score, info


@dataclass(frozen=True)
class NestedRemlFit:
    """REML fit of an unbalanced nested layout with Wald intervals.

    Attributes:
        stages: 2 or 3.
        names: Component names from the top stage down; the last is the
            repeatability.
        estimates: REML variances in that order (zero on the boundary).
        boundary: Names of components estimated at zero.
        lower: Lower ends of the log-scale Wald intervals (``nan`` for a
            boundary component or when the information is singular).
        upper: Upper ends.
        log_se: Standard errors of the log variances (``nan`` as above).
        total: Total variance ``sum(estimates)`` with its interval.
        total_interval: Log-scale Wald interval of the total variance.
        mean: Generalized least-squares mean at the estimates.
        mean_se: ``1 / sqrt(1'V^-1 1)``, conditional on the variances.
        loglik: Restricted log-likelihood at the estimates.
        level: Coverage of the intervals.
        n_readings: Number of readings.
        iterations: Fisher-scoring iterations used.
        converged: Whether the update fell below the tolerance.
        notes: Plain statements about boundaries or non-convergence.

    References:
        [EQ-MEAS-MSA-040], [EQ-MEAS-MSA-041], [EQ-MEAS-MSA-042].

    """

    stages: int
    names: tuple[str, ...]
    estimates: tuple[float, ...]
    boundary: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    log_se: tuple[float, ...]
    total: float
    total_interval: tuple[float, float]
    mean: float
    mean_se: float
    loglik: float
    level: float
    n_readings: int
    iterations: int
    converged: bool
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-040")
def _start(groups: Layout, stages: int) -> list[float]:
    """Return starting variances from the pooled within-cell variance.

    Args:
        groups: Groups of cells of readings.
        stages: 2 or 3.

    Returns:
        Positive starting variances in the order of :func:`_names`.

    Raises:
        ValueError: If all readings are equal.

    References:
        [EQ-MEAS-MSA-040]. No mathematical equation is evaluated.

    """
    flat = [v for g in groups for c in g for v in c]
    mean = math.fsum(flat) / len(flat)
    total = math.fsum((v - mean) ** 2 for v in flat) / (len(flat) - 1)
    if total <= 0.0:
        raise ValueError("all readings are equal; no variance can be estimated")
    ss = math.fsum(
        (v - math.fsum(c) / len(c)) ** 2 for g in groups for c in g for v in c
    )
    df = sum(len(c) - 1 for g in groups for c in g)
    pooled = ss / df if ss > 0.0 else 0.0
    e0 = pooled if pooled > 0.0 else 0.05 * total
    rest = max(total - e0, 0.1 * total) / (stages - 1)
    return [rest] * (stages - 1) + [e0]


@_equation("EQ-MEAS-MSA-041")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _solve_free(
    groups: Layout, stages: int, var: list[float], free: list[int], scale: float
) -> tuple[list[float], int, bool, bool]:
    """Run Fisher scoring on the log variances of the free components.

    Args:
        groups: Groups of cells of readings.
        stages: 2 or 3.
        var: Starting variances (updated copy returned).
        free: Indices of the components that may move.
        scale: Overall variance scale, used for the floor.

    Returns:
        The variances, the iterations, whether the update fell below the
        tolerance and whether a free component hit the floor.

    Equation:
        [EQ-MEAS-MSA-041].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    var = list(var)
    floor = _FLOOR * scale
    theta = {k: math.log(max(var[k], floor)) for k in free}
    for k in free:
        var[k] = math.exp(theta[k])
    current = _loglik(groups, var, stages)
    hit = False
    for it in range(1, _MAX_ITER + 1):
        score, info = _score_information(groups, var, stages)
        grad = [score[k] * var[k] for k in free]
        mat = [[info[k][m] * var[k] * var[m] for m in free] for k in free]
        try:
            inv = inverse_spd(tuple(tuple(row) for row in mat))
        except ValueError:
            return var, it, False, hit
        step = [
            math.fsum(inv[i][j] * grad[j] for j in range(len(free)))
            for i in range(len(free))
        ]
        big = max(abs(s) for s in step)
        if big > 3.0:
            step = [s * 3.0 / big for s in step]
        scale_step = 1.0
        while True:
            trial = list(var)
            for i, k in enumerate(free):
                trial[k] = math.exp(
                    max(theta[k] + scale_step * step[i], math.log(floor))
                )
            value = _loglik(groups, trial, stages)
            if value >= current - 1e-13 or scale_step < 1e-10:
                break
            scale_step *= 0.5
        moved = 0.0
        for i, k in enumerate(free):
            new_theta = max(theta[k] + scale_step * step[i], math.log(floor))
            moved = max(moved, abs(new_theta - theta[k]))
            theta[k] = new_theta
            var[k] = trial[k]
        current = value
        if any(theta[k] <= math.log(floor) + 1e-9 for k in free):
            hit = True
            return var, it, False, hit
        if moved < _TOL:
            return var, it, True, hit
    return var, _MAX_ITER, False, hit


@_equation("EQ-MEAS-MSA-040")
@_equation("EQ-MEAS-MSA-041")
@_equation("EQ-MEAS-MSA-042")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_nested_reml",
    operation="measurement.quality_control.nested_variance_components",
)
def fit_nested_reml(
    y: Sequence[Sequence[Sequence[float]]] | Sequence[Sequence[float]],
    *,
    level: float = 0.95,
) -> NestedRemlFit:
    """Fit an unbalanced two-stage or three-stage nested layout by REML.

    The log variances are moved by Fisher scoring with the expected REML
    information and step halving on the restricted likelihood, from
    starting values built from the pooled within-cell variance. A component
    that reaches zero is fixed at zero and released only if its score at
    zero is positive. The Wald interval of each free variance is
    ``exp(log v +- z se)`` with ``se`` from the inverse information on the
    log scale; the total variance has its own interval. For a balanced
    layout with interior estimates the fit equals the ANOVA estimates.

    Args:
        y: ``y[i][k]`` (two-stage, group ``i``) or ``y[i][j][k]``
            (three-stage, cell ``j`` of group ``i``); sizes may differ.
        level: Coverage of the intervals.

    Returns:
        The estimates, intervals and diagnostics.

    Raises:
        ValueError: If the layout is too small, ragged in depth or not
            finite, or the level is invalid.

    Equation:
        [EQ-MEAS-MSA-040], [EQ-MEAS-MSA-041], [EQ-MEAS-MSA-042].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    p = _level(level)
    groups, stages = _layout(y)
    names = _names(stages)
    var = _start(groups, stages)
    scale = math.fsum(var)
    free = list(range(stages))
    zero: list[int] = []
    notes: list[str] = []
    total_iter = 0
    converged = False
    for _ in range(2 * stages + 2):
        for k in zero:
            var[k] = 0.0
        var, used, converged, hit = _solve_free(groups, stages, var, free, scale)
        total_iter += used
        if hit:
            floor_k = [k for k in free if var[k] <= _FLOOR * scale * (1.0 + 1e-6)]
            movable = [k for k in floor_k if k != stages - 1]
            if not movable:
                notes.append("the repeatability reached the floor; no interval")
                break
            for k in movable:
                free.remove(k)
                zero.append(k)
            continue
        released = False
        if zero:
            score, _ = _score_information(groups, var, stages)
            for k in list(zero):
                if score[k] > 1e-9 * max(abs(x) for x in score + [1.0]):
                    zero.remove(k)
                    free.append(k)
                    var[k] = 0.01 * scale
                    released = True
            free.sort()
        if not released:
            break
    for k in zero:
        var[k] = 0.0
    if not converged:
        notes.append("Fisher scoring did not meet its tolerance")
    score, info = _score_information(groups, var, stages)
    lower = [math.nan] * stages
    upper = [math.nan] * stages
    log_se = [math.nan] * stages
    total = math.fsum(var)
    total_interval = (math.nan, math.nan)
    z = _NORMAL.quantile(0.5 + p / 2.0)
    try:
        sub = [[info[i][j] for j in free] for i in free]
        cov = inverse_spd(tuple(tuple(row) for row in sub))
        for pos, k in enumerate(free):
            se = math.sqrt(cov[pos][pos]) / var[k]
            log_se[k] = se
            lower[k], upper[k] = _wald(var[k], se, z)
        vt = math.fsum(cov[i][j] for i in range(len(free)) for j in range(len(free)))
        se_t = math.sqrt(vt) / total
        total_interval = _wald(total, se_t, z)
    except ValueError:
        notes.append("the information matrix is singular; no interval")
    if zero:
        notes.append(
            "boundary estimate (zero) for "
            + ", ".join(names[k] for k in zero)
            + ": the other intervals are conditional on it"
        )
    s_sum = 0.0
    t_sum = 0.0
    for cells in groups:
        _, inv, flat = _group_blocks(cells, var, stages)
        w = [math.fsum(row) for row in inv]
        s_sum += math.fsum(w)
        t_sum += math.fsum(wi * yi for wi, yi in zip(w, flat, strict=True))
    return NestedRemlFit(
        stages=stages,
        names=names,
        estimates=tuple(var),
        boundary=tuple(names[k] for k in zero),
        lower=tuple(lower),
        upper=tuple(upper),
        log_se=tuple(log_se),
        total=total,
        total_interval=total_interval,
        mean=t_sum / s_sum,
        mean_se=1.0 / math.sqrt(s_sum),
        loglik=_loglik(groups, var, stages),
        level=p,
        n_readings=sum(len(c) for g in groups for c in g),
        iterations=total_iter,
        converged=converged,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class NestedRemlStudy:
    """Seeded bias and coverage of the REML fit and its Wald intervals.

    Attributes:
        names: Component names, top stage first.
        truth: True variances.
        replications: Data sets simulated.
        bias: Mean of ``estimate - truth`` over the replications.
        bias_se: Monte Carlo standard error of each bias.
        coverage: Fraction of replications whose interval held the truth,
            among those with an interval.
        coverage_se: Standard error ``sqrt(c (1 - c) / n)`` of each.
        with_interval: Replications in which the component had an interval.
        boundary: Replications in which the component was fixed at zero.
        total_coverage: Coverage of the interval of the total variance.
        total_coverage_se: Its standard error.
        level: Nominal coverage.
        seed: Seed of the generator.

    References:
        [EQ-MEAS-MSA-042].

    """

    names: tuple[str, ...]
    truth: tuple[float, ...]
    replications: int
    bias: tuple[float, ...]
    bias_se: tuple[float, ...]
    coverage: tuple[float, ...]
    coverage_se: tuple[float, ...]
    with_interval: tuple[int, ...]
    boundary: tuple[int, ...]
    total_coverage: float
    total_coverage_se: float
    level: float
    seed: int


@_equation("EQ-MEAS-MSA-042")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_reml_study", operation="measurement.gauge.estimator_simulation"
)
def nested_reml_study(
    sizes: Sequence[Sequence[int]] | Sequence[int],
    variances: Sequence[float],
    *,
    replications: int = 200,
    level: float = 0.95,
    seed: int = 1,
) -> NestedRemlStudy:
    """Simulate a nested layout of fixed shape and summarise the REML fits.

    Args:
        sizes: Readings per group (two-stage, ``[n_1, n_2, ...]``) or per
            cell (three-stage, ``[[n_11, n_12, ...], ...]``).
        variances: True ``(sigma_A^2, sigma_e^2)`` or
            ``(sigma_A^2, sigma_B^2, sigma_e^2)``.
        replications: Number of simulated data sets.
        level: Nominal coverage.
        seed: Seed of ``random.Random``.

    Returns:
        Bias and coverage with Monte Carlo standard errors.

    Raises:
        ValueError: If the shape, the variances or the counts are invalid.

    Equation:
        [EQ-MEAS-MSA-042].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    p = _level(level)
    if replications < 2:
        raise ValueError("replications must be at least 2")
    three = len(sizes) > 0 and isinstance(sizes[0], (list, tuple))
    stages = 3 if three else 2
    truth = _check_variances(variances, stages)
    shape: list[list[int]] = (
        [list(map(int, g)) for g in sizes]  # type: ignore[arg-type]
        if three
        else [[int(n)] for n in sizes]  # type: ignore[arg-type]
    )
    rng = random.Random(seed)
    sd = [math.sqrt(v) for v in truth]
    names = _names(stages)
    diffs: list[list[float]] = [[] for _ in range(stages)]
    hits = [0] * stages
    counted = [0] * stages
    edge = [0] * stages
    total_hits = 0
    total_counted = 0
    for _ in range(replications):
        data: list[Any] = []
        for cells in shape:
            top = rng.gauss(0.0, sd[0]) if three else 0.0
            group = []
            for n in cells:
                mid = rng.gauss(0.0, sd[1]) if three else rng.gauss(0.0, sd[0])
                group.append(
                    [10.0 + top + mid + rng.gauss(0.0, sd[-1]) for _ in range(n)]
                )
            data.append(group if three else group[0])
        fit = fit_nested_reml(data, level=p)
        for k in range(stages):
            diffs[k].append(fit.estimates[k] - truth[k])
            if k in {names.index(b) for b in fit.boundary}:
                edge[k] += 1
            if not math.isnan(fit.lower[k]):
                counted[k] += 1
                hits[k] += fit.lower[k] <= truth[k] <= fit.upper[k]
        if not math.isnan(fit.total_interval[0]):
            total_counted += 1
            total_hits += (
                fit.total_interval[0] <= math.fsum(truth) <= fit.total_interval[1]
            )
    bias = [math.fsum(d) / replications for d in diffs]
    bias_se = [
        math.sqrt(
            math.fsum((x - b) ** 2 for x in d) / (replications - 1) / replications
        )
        for d, b in zip(diffs, bias, strict=True)
    ]
    cov = [h / c if c else math.nan for h, c in zip(hits, counted, strict=True)]
    cov_se = [
        math.sqrt(c * (1.0 - c) / n) if n else math.nan
        for c, n in zip(cov, counted, strict=True)
    ]
    tc = total_hits / total_counted if total_counted else math.nan
    return NestedRemlStudy(
        names=names,
        truth=tuple(truth),
        replications=replications,
        bias=tuple(bias),
        bias_se=tuple(bias_se),
        coverage=tuple(cov),
        coverage_se=tuple(cov_se),
        with_interval=tuple(counted),
        boundary=tuple(edge),
        total_coverage=tc,
        total_coverage_se=math.sqrt(tc * (1.0 - tc) / total_counted)
        if total_counted
        else math.nan,
        level=p,
        seed=seed,
    )
