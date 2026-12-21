"""REML of unbalanced fully nested layouts with any number of stages.

:mod:`uncertis.measurement.quality_control.msa_unbalanced_nested` fits two-stage and
three-stage layouts. This module takes the readings as nested lists of any
depth ``s >= 2``: ``y[i_1][i_2]...[i_(s-1)][k]``, the units of stage ``l``
being the elements at depth ``l`` (the groups at stage 1, the cells that
hold the readings at stage ``s - 1``) and the readings the last stage, with
any number of children per unit::

    y_(i_1 ... i_(s-1) k) = mu + A_1(i_1) + A_2(i_1 i_2) + ... + e_k

with independent normal effects of variances ``sigma_1^2, ..., sigma_(s-1)^2``
and the repeatability ``sigma_s^2``. The groups are independent, so the
covariance of the readings is block diagonal and the block of a group is
``V = sum_l sigma_l^2 K_l`` with ``K_l`` the indicator pattern of the units of
stage ``l`` (derived here).

- The restricted log-likelihood is evaluated in ``O(N)`` by a recursion over
  the tree (the matrix determinant lemma and the inverse of a
  compound-symmetric block, applied unit by unit from the readings up).
- The REML score and the expected information of the variances are
  evaluated for the general design, one group block at a time, from the
  sums of the inverse block over the units of each stage.
- The variances are found by Fisher scoring on the log scale with step
  halving; a component whose maximum lies on the boundary is fixed at zero
  and released only if its score at zero is positive. Wald intervals are
  computed on the log scale from the inverse information, and the
  covariance of the estimates is returned.
- A seeded study reports bias and coverage.

For two and three stages the fit equals that of
:func:`uncertis.measurement.fit_nested_reml`. Every interval is a
large-sample statement.

References:
    [EQ-MEAS-MSA-073], [EQ-MEAS-MSA-074], [EQ-MEAS-MSA-075],
    [EQ-MEAS-MSA-076], [REF-PATTERSON-THOMPSON-1971].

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
from uncertis.numerics.linalg import cholesky, inverse_spd
from uncertis.stats.distributions import Normal

__all__ = [
    "NestedDepthFit",
    "NestedDepthStudy",
    "fit_nested_depth_reml",
    "nested_depth_reml_study",
    "nested_depth_restricted_loglik",
    "nested_depth_score_information",
]

_NORMAL = Normal(0.0, 1.0)
_FLOOR = 1e-9
_MAX_ITER = 300
_TOL = 1e-11


@dataclass(frozen=True)
class _Group:
    """One group of the layout in two forms.

    Attributes:
        tree: The nested lists of readings of the group.
        flat: The readings in order.
        units: ``units[l - 1]`` lists the units of stage ``l`` as lists of
            positions in ``flat``; stage 1 is the whole group and the last
            stage the single readings.

    References:
        [EQ-MEAS-MSA-073].

    """

    tree: Any
    flat: list[float]
    units: list[list[list[int]]]


@_equation("EQ-MEAS-MSA-075")
def _level(level: float) -> float:
    """Validate a coverage probability strictly inside ``(0, 1)``.

    Args:
        level: Coverage probability.

    Returns:
        ``level`` as a float.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1.

    References:
        [EQ-MEAS-MSA-075]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return p


@_equation("EQ-MEAS-MSA-073")
def _is_list(node: object) -> bool:
    """Return whether a node is a list or a tuple.

    Args:
        node: Any object.

    Returns:
        ``True`` for a list or a tuple.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    return isinstance(node, (list, tuple))


@_equation("EQ-MEAS-MSA-073")
def _depth(y: Any) -> int:
    """Return the nesting depth of a layout read along its first elements.

    Args:
        y: Readings as nested lists.

    Returns:
        The number of list levels above the first reading.

    Raises:
        ValueError: If a list on the way is empty.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    depth = 0
    node = y
    while _is_list(node):
        if len(node) == 0:
            raise ValueError("every unit needs at least one element")
        depth += 1
        node = node[0]
    return depth


@_equation("EQ-MEAS-MSA-073")
def _build(
    node: Any,
    remaining: int,
    stage: int,
    flat: list[float],
    units: list[list[list[int]]],
) -> Any:
    """Collect the readings and the units of one subtree.

    Args:
        node: The unit as nested lists.
        remaining: List levels left below and including this unit; 1 for a
            cell of readings.
        stage: Stage of this unit (1 for the group).
        flat: Readings found so far (extended).
        units: Units by stage (extended).

    Returns:
        The subtree with validated float readings.

    Raises:
        ValueError: If the nesting is not the same everywhere, a unit is
            empty or a reading is not finite.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    if not _is_list(node) or len(node) == 0:
        raise ValueError("units must be nonempty lists at one depth everywhere")
    start = len(flat)
    if remaining == 1:
        if any(_is_list(v) for v in node):
            raise ValueError("the nesting depth must be the same everywhere")
        tree: Any = [require_finite_real(v, name="reading") for v in node]
        flat.extend(tree)
    else:
        tree = [_build(c, remaining - 1, stage + 1, flat, units) for c in node]
    units[stage - 1].append(list(range(start, len(flat))))
    return tree


@_equation("EQ-MEAS-MSA-073")
def _layout(y: Any) -> tuple[list[_Group], int]:
    """Normalise a nested array of any depth to groups.

    Args:
        y: ``y[i_1]...[k]`` with depth ``s >= 2``, ragged allowed.

    Returns:
        The groups and the number of stages ``s``.

    Raises:
        ValueError: If the depth is below 2 or not constant, a unit is empty,
            a reading is not finite, fewer than two groups are given, no
            cell has two readings or no unit of the stages above the cells
            has two children.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    if not _is_list(y) or len(y) < 2:
        raise ValueError("a nested study needs at least two groups")
    stages = _depth(y)
    if stages < 2:
        raise ValueError("the layout needs at least two stages")
    groups: list[_Group] = []
    for node in y:
        flat: list[float] = []
        units: list[list[list[int]]] = [[] for _ in range(stages)]
        tree = _build(node, stages - 1, 1, flat, units)
        units[stages - 1] = [[i] for i in range(len(flat))]
        groups.append(_Group(tree, flat, units))
    if not any(len(c) >= 2 for g in groups for c in g.units[stages - 2]):
        raise ValueError("at least one cell needs two readings")
    return groups, stages


@_equation("EQ-MEAS-MSA-073")
def _names(stages: int) -> tuple[str, ...]:
    """Return the component names from the top stage down.

    Args:
        stages: Number of stages.

    Returns:
        ``("stage 1", ..., "stage s-1", "repeatability")``.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    return tuple(f"stage {k}" for k in range(1, stages)) + ("repeatability",)


@_equation("EQ-MEAS-MSA-073")
def _check_variances(variances: Sequence[float], stages: int) -> list[float]:
    """Validate the variance vector of a layout.

    Args:
        variances: Candidate variances, top stage first.
        stages: Number of stages.

    Returns:
        The variances as floats.

    Raises:
        ValueError: If the length is wrong, a variance is negative or the
            repeatability is not positive.

    References:
        [EQ-MEAS-MSA-073]. No mathematical equation is evaluated.

    """
    if len(variances) != stages:
        raise ValueError(f"{stages} variances are required")
    v = [require_finite_real(x, name="variance") for x in variances]
    if any(x < 0.0 for x in v) or v[-1] <= 0.0:
        raise ValueError("variances must be non-negative, repeatability positive")
    return v


@_equation("EQ-MEAS-MSA-073")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _apply_effect(
    summary: tuple[float, float, float, float], sigma: float
) -> tuple[float, float, float, float]:
    """Add a shared effect of variance ``sigma`` to a unit's readings.

    With ``(q, t, quad, ld) = (1' V^-1 1, 1' V^-1 y, y' V^-1 y, log |V|)`` of
    the readings of the children, the unit has covariance ``V + sigma 1 1'``
    and, with ``h = 1 + sigma q``, the summary ``(q / h, t / h, quad - sigma
    t^2 / h, ld + log h)``.

    Args:
        summary: ``(q, t, quad, ld)`` of the children.
        sigma: Variance of the shared effect.

    Returns:
        The summary of the unit.

    Equation:
        [EQ-MEAS-MSA-073].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    q, t, quad, ld = summary
    h = 1.0 + sigma * q
    return q / h, t / h, quad - sigma * t * t / h, ld + math.log(h)


@_equation("EQ-MEAS-MSA-073")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _summary(
    node: Any, remaining: int, var: Sequence[float], stages: int
) -> tuple[float, float, float, float]:
    """Return ``(1' V^-1 1, 1' V^-1 y, y' V^-1 y, log |V|)`` of one unit.

    Args:
        node: The unit as nested lists of readings.
        remaining: List levels left; 1 for a cell.
        var: Variances, top stage first.
        stages: Number of stages.

    Returns:
        The four sums of the unit's readings.

    Equation:
        [EQ-MEAS-MSA-073].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    stage = stages - remaining
    if remaining == 1:
        a = var[stages - 1]
        n = len(node)
        s = math.fsum(node)
        raw = math.fsum(v * v for v in node)
        base = (n / a, s / a, raw / a, n * math.log(a))
    else:
        parts = [_summary(c, remaining - 1, var, stages) for c in node]
        base = (
            math.fsum(p[0] for p in parts),
            math.fsum(p[1] for p in parts),
            math.fsum(p[2] for p in parts),
            math.fsum(p[3] for p in parts),
        )
    return _apply_effect(base, var[stage - 1])


@_equation("EQ-MEAS-MSA-073")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _loglik(groups: list[_Group], var: Sequence[float], stages: int) -> float:
    """Evaluate the restricted log-likelihood by the recursion over the tree.

    Args:
        groups: The groups of the layout.
        var: Variances, top stage first.
        stages: Number of stages.

    Returns:
        ``-(N-1)/2 log(2 pi) - (log|V| + log(1'V^-1 1) + r'V^-1 r) / 2``.

    Equation:
        [EQ-MEAS-MSA-073].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    n_total = 0
    s_sum = t_sum = yvy = logdet = 0.0
    for g in groups:
        q, t, quad, ld = _summary(g.tree, stages - 1, var, stages)
        n_total += len(g.flat)
        s_sum += q
        t_sum += t
        yvy += quad
        logdet += ld
    mu = t_sum / s_sum
    rvr = yvy - mu * mu * s_sum
    return -0.5 * (n_total - 1) * math.log(2.0 * math.pi) - 0.5 * (
        logdet + math.log(s_sum) + rvr
    )


@_equation("EQ-MEAS-MSA-073")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_depth_restricted_loglik",
    operation="measurement.variance_components.nested_restricted_loglik",
)
def nested_depth_restricted_loglik(y: Any, variances: Sequence[float]) -> float:
    """Return the restricted log-likelihood of a nested layout of any depth.

    Args:
        y: ``y[i_1]...[i_(s-1)][k]``, unequal sizes allowed, depth ``s >= 2``.
        variances: ``(sigma_1^2, ..., sigma_(s-1)^2, sigma_s^2)``; the
            repeatability must be positive, the others non-negative.

    Returns:
        The restricted log-likelihood, evaluated without forming ``V``.

    Raises:
        ValueError: If the layout or the variances are invalid.

    Equation:
        [EQ-MEAS-MSA-073].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    groups, stages = _layout(y)
    return _loglik(groups, _check_variances(variances, stages), stages)


@_equation("EQ-MEAS-MSA-074")
def _group_block(
    g: _Group, var: Sequence[float]
) -> tuple[list[list[float]], list[float]]:
    """Return ``V_g^-1`` and the row sums ``V_g^-1 1`` of one group.

    Args:
        g: The group.
        var: Variances, top stage first.

    Returns:
        The inverse block and its row sums.

    Raises:
        ValueError: If the block is not positive definite.

    References:
        [EQ-MEAS-MSA-074]. No mathematical equation is evaluated.

    """
    n = len(g.flat)
    cov = [[0.0] * n for _ in range(n)]
    for v, comp in zip(var, g.units, strict=True):
        if v == 0.0:
            continue
        for unit in comp:
            for r in unit:
                row = cov[r]
                for c in unit:
                    row[c] += v
    inv = [list(row) for row in inverse_spd(tuple(tuple(row) for row in cov))]
    return inv, [math.fsum(row) for row in inv]


@_equation("EQ-MEAS-MSA-074")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _score_information(
    groups: list[_Group], var: Sequence[float], stages: int
) -> tuple[list[float], list[list[float]]]:
    """Compute the REML score and expected information of the variances.

    With ``P = V^-1 - V^-1 1 1' V^-1 / 1' V^-1 1`` and ``K_k = sum_u 1_u 1_u'``
    over the units ``u`` of stage ``k``, the score is
    ``(y' P K_k P y - tr(P K_k)) / 2`` and the information
    ``tr(P K_k P K_l) / 2``, evaluated from the sums ``1_u' V_g^-1 1_v`` of
    each group block.

    Args:
        groups: The groups of the layout.
        var: Variances, top stage first.
        stages: Number of stages.

    Returns:
        The score vector and the information matrix.

    Equation:
        [EQ-MEAS-MSA-074].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    k_n = stages
    blocks = []
    s_sum = t_sum = 0.0
    for g in groups:
        inv, w = _group_block(g, var)
        s_sum += math.fsum(w)
        t_sum += math.fsum(wi * yi for wi, yi in zip(w, g.flat, strict=True))
        blocks.append((g, inv, w))
    mu = t_sum / s_sum
    t1 = [[0.0] * k_n for _ in range(k_n)]
    t2 = [[0.0] * k_n for _ in range(k_n)]
    t3 = [0.0] * k_n
    tr_q = [0.0] * k_n
    quad = [0.0] * k_n
    for g, inv, w in blocks:
        flat = g.flat
        n = len(flat)
        z = [math.fsum(inv[r][c] * (flat[c] - mu) for c in range(n)) for r in range(n)]
        wu = [[math.fsum(w[r] for r in u) for u in comp] for comp in g.units]
        zu = [[math.fsum(z[r] for r in u) for u in comp] for comp in g.units]
        mats = [
            [[math.fsum(inv[t][s] for t in u) for s in range(n)] for u in comp]
            for comp in g.units
        ]
        for k in range(k_n):
            tr_q[k] += math.fsum(
                math.fsum(mats[k][iu][r] for r in u) for iu, u in enumerate(g.units[k])
            )
            quad[k] += math.fsum(x * x for x in zu[k])
            t3[k] += math.fsum(x * x for x in wu[k])
            for lc in range(k, k_n):
                m_kl = [
                    [math.fsum(mats[k][iu][r] for r in v) for v in g.units[lc]]
                    for iu in range(len(g.units[k]))
                ]
                t1[k][lc] += math.fsum(x * x for row in m_kl for x in row)
                t2[k][lc] += math.fsum(
                    wu[k][iu] * m_kl[iu][iv] * wu[lc][iv]
                    for iu in range(len(g.units[k]))
                    for iv in range(len(g.units[lc]))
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


@_equation("EQ-MEAS-MSA-074")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_depth_score_information",
    operation="measurement.variance_components.nested_reml_score_information",
)
def nested_depth_score_information(
    y: Any, variances: Sequence[float]
) -> tuple[list[float], list[list[float]]]:
    """Return the REML score and expected information of the variances.

    The score and the information are derivatives with respect to the
    variances (not their logs): ``(y' P K_k P y - tr(P K_k)) / 2`` and
    ``tr(P K_k P K_l) / 2``.

    Args:
        y: ``y[i_1]...[k]`` of depth ``s >= 2``.
        variances: ``(sigma_1^2, ..., sigma_s^2)``.

    Returns:
        The score vector and the information matrix.

    Raises:
        ValueError: If the layout or the variances are invalid.

    Equation:
        [EQ-MEAS-MSA-074].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    groups, stages = _layout(y)
    return _score_information(groups, _check_variances(variances, stages), stages)


@dataclass(frozen=True)
class NestedDepthFit:
    """REML fit of an unbalanced nested layout of any depth.

    Attributes:
        stages: Number of stages ``s``.
        names: Component names from the top stage down; the last is the
            repeatability.
        estimates: REML variances in that order (zero on the boundary).
        boundary: Names of components estimated at zero.
        lower: Lower ends of the log-scale Wald intervals (``nan`` for a
            boundary component or when the information is singular).
        upper: Upper ends.
        log_se: Standard errors of the log variances (``nan`` as above).
        covariance: Inverse expected information of the variances (on the
            variance scale; ``nan`` rows and columns for boundary components
            and everywhere when the information is singular).
        total: Total variance ``sum(estimates)``.
        total_interval: Log-scale Wald interval of the total variance.
        mean: Generalized least-squares mean at the estimates.
        mean_se: ``1 / sqrt(1'V^-1 1)``, conditional on the variances.
        loglik: Restricted log-likelihood at the estimates.
        level: Coverage of the intervals.
        n_readings: Number of readings.
        n_units: Number of units of each stage (the readings for the last).
        iterations: Fisher-scoring iterations used.
        converged: Whether the update fell below the tolerance.
        notes: Plain statements about boundaries or non-convergence.

    References:
        [EQ-MEAS-MSA-073], [EQ-MEAS-MSA-074], [EQ-MEAS-MSA-075].

    """

    stages: int
    names: tuple[str, ...]
    estimates: tuple[float, ...]
    boundary: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    log_se: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    total: float
    total_interval: tuple[float, float]
    mean: float
    mean_se: float
    loglik: float
    level: float
    n_readings: int
    n_units: tuple[int, ...]
    iterations: int
    converged: bool
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-075")
def _start(groups: list[_Group], stages: int) -> list[float]:
    """Return starting variances from the pooled within-cell variance.

    Args:
        groups: The groups of the layout.
        stages: Number of stages.

    Returns:
        Positive starting variances, top stage first.

    Raises:
        ValueError: If all readings are equal.

    References:
        [EQ-MEAS-MSA-075]. No mathematical equation is evaluated.

    """
    flat = [v for g in groups for v in g.flat]
    mean = math.fsum(flat) / len(flat)
    total = math.fsum((v - mean) ** 2 for v in flat) / (len(flat) - 1)
    if total <= 0.0:
        raise ValueError("all readings are equal; no variance can be estimated")
    ss = 0.0
    df = 0
    for g in groups:
        for cell in g.units[stages - 2]:
            vals = [g.flat[i] for i in cell]
            m = math.fsum(vals) / len(vals)
            ss += math.fsum((v - m) ** 2 for v in vals)
            df += len(vals) - 1
    pooled = ss / df if ss > 0.0 else 0.0
    e0 = pooled if pooled > 0.0 else 0.05 * total
    rest = max(total - e0, 0.1 * total) / (stages - 1)
    return [rest] * (stages - 1) + [e0]


@_equation("EQ-MEAS-MSA-075")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
def _solve_free(
    groups: list[_Group],
    stages: int,
    var: list[float],
    free: list[int],
    scale: float,
) -> tuple[list[float], int, bool, bool]:
    """Run Fisher scoring on the log variances of the free components.

    Args:
        groups: The groups of the layout.
        stages: Number of stages.
        var: Starting variances (a copy is returned).
        free: Indices of the components that may move.
        scale: Overall variance scale, used for the floor.

    Returns:
        The variances, the iterations, whether the update fell below the
        tolerance and whether a free component hit the floor.

    Equation:
        [EQ-MEAS-MSA-075].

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


@_equation("EQ-MEAS-MSA-075")
def _require_identified(info: list[list[float]]) -> None:
    """Refuse an information matrix that is singular to working precision.

    The Cholesky factor of the matrix is formed; the squared pivot of each
    row relative to its diagonal element is the part of that component not
    explained by the components before it, and a value below ``1e-9`` means
    the layout cannot separate the components.

    Args:
        info: Expected information of the free components.

    Raises:
        ValueError: If the matrix is not positive definite or a pivot is
            negligible.

    References:
        [EQ-MEAS-MSA-075]. No mathematical equation is evaluated.

    """
    low = cholesky(tuple(tuple(row) for row in info))
    for i, row in enumerate(low):
        if row[i] * row[i] <= 1e-9 * info[i][i]:
            raise ValueError("the information matrix is singular")


@_equation("EQ-MEAS-MSA-073")
@_equation("EQ-MEAS-MSA-074")
@_equation("EQ-MEAS-MSA-075")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_nested_depth_reml",
    operation="measurement.variance_components.nested_reml_fit",
)
def fit_nested_depth_reml(y: Any, *, level: float = 0.95) -> NestedDepthFit:
    """Fit an unbalanced nested layout of any depth by REML.

    The log variances are moved by Fisher scoring with the expected REML
    information and step halving on the restricted likelihood, from starting
    values built from the pooled within-cell variance. A component that
    reaches zero is fixed at zero and released only if its score at zero is
    positive. The Wald interval of each free variance is
    ``exp(log v +- z se)`` with ``se`` from the inverse information on the
    log scale; the total variance has its own interval. When two adjacent
    stages are confounded by the layout (every unit of a stage has one child)
    the information is singular and no interval is given.

    Args:
        y: ``y[i_1]...[i_(s-1)][k]`` with ``s >= 2`` stages; sizes may
            differ.
        level: Coverage of the intervals.

    Returns:
        The estimates, intervals, covariance and diagnostics.

    Raises:
        ValueError: If the layout is too small, ragged in depth or not
            finite, or the level is invalid.

    Equation:
        [EQ-MEAS-MSA-073], [EQ-MEAS-MSA-074], [EQ-MEAS-MSA-075].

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
                if score[k] > 1e-9 * max(abs(x) for x in [*score, 1.0]):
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
    _, info = _score_information(groups, var, stages)
    lower = [math.nan] * stages
    upper = [math.nan] * stages
    log_se = [math.nan] * stages
    cov_full = [[math.nan] * stages for _ in range(stages)]
    total = math.fsum(var)
    total_interval = (math.nan, math.nan)
    z = _NORMAL.quantile(0.5 + p / 2.0)
    try:
        sub = [[info[i][j] for j in free] for i in free]
        _require_identified(sub)
        cov = inverse_spd(tuple(tuple(row) for row in sub))
        for a, ka in enumerate(free):
            for b, kb in enumerate(free):
                cov_full[ka][kb] = cov[a][b]
            se = math.sqrt(cov[a][a]) / var[ka]
            log_se[ka] = se
            lower[ka], upper[ka] = _wald(var[ka], se, z)
        vt = math.fsum(cov[i][j] for i in range(len(free)) for j in range(len(free)))
        total_interval = _wald(total, math.sqrt(vt) / total, z)
    except ValueError:
        notes.append(
            "the information matrix is singular, the layout does not separate "
            "the stages; the estimates are not reliable and there is no interval"
        )
    if zero:
        notes.append(
            "boundary estimate (zero) for "
            + ", ".join(names[k] for k in zero)
            + ": the other intervals are conditional on it"
        )
    s_sum = t_sum = 0.0
    for g in groups:
        _, w = _group_block(g, var)
        s_sum += math.fsum(w)
        t_sum += math.fsum(wi * yi for wi, yi in zip(w, g.flat, strict=True))
    n_units = tuple(sum(len(g.units[k]) for g in groups) for k in range(stages))
    return NestedDepthFit(
        stages=stages,
        names=names,
        estimates=tuple(var),
        boundary=tuple(names[k] for k in zero),
        lower=tuple(lower),
        upper=tuple(upper),
        log_se=tuple(log_se),
        covariance=tuple(tuple(row) for row in cov_full),
        total=total,
        total_interval=total_interval,
        mean=t_sum / s_sum,
        mean_se=1.0 / math.sqrt(s_sum),
        loglik=_loglik(groups, var, stages),
        level=p,
        n_readings=sum(len(g.flat) for g in groups),
        n_units=n_units,
        iterations=total_iter,
        converged=converged,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class NestedDepthStudy:
    """Seeded bias and coverage of the REML fit and its Wald intervals.

    Attributes:
        names: Component names, top stage first.
        truth: True variances.
        replications: Data sets simulated.
        bias: Mean of ``estimate - truth``.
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
        [EQ-MEAS-MSA-076].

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


@_equation("EQ-MEAS-MSA-076")
def _shape_depth(sizes: Any) -> int:
    """Return the depth of a nested list of reading counts.

    Args:
        sizes: Counts as nested lists.

    Returns:
        The number of list levels above the first count.

    Raises:
        ValueError: If a list is empty or the first leaf is not an integer.

    References:
        [EQ-MEAS-MSA-076]. No mathematical equation is evaluated.

    """
    depth = 0
    node = sizes
    while _is_list(node):
        if len(node) == 0:
            raise ValueError("every unit needs at least one child")
        depth += 1
        node = node[0]
    if isinstance(node, bool) or not isinstance(node, int):
        raise ValueError("the leaves of sizes must be reading counts")
    return depth


@_equation("EQ-MEAS-MSA-076")
def _draw(
    shape: Any,
    stage: int,
    parent: float,
    sd: Sequence[float],
    rng: random.Random,
    base: float,
) -> list[Any]:
    """Draw the readings of one simulated unit.

    Args:
        shape: Counts of the unit (an integer for a cell).
        stage: Stage of the unit.
        parent: Sum of the effects of the stages above.
        sd: Standard deviations, top stage first.
        rng: Random generator.
        base: General mean.

    Returns:
        The nested readings of the unit.

    Raises:
        ValueError: If the shape is ragged in depth or a count is below 1.

    References:
        [EQ-MEAS-MSA-076]. No mathematical equation is evaluated.

    """
    offset = parent + rng.gauss(0.0, sd[stage - 1])
    last = len(sd) - 1
    if isinstance(shape, int) and not isinstance(shape, bool):
        if stage != last or shape < 1:
            raise ValueError("sizes must have one depth and counts of at least 1")
        return [base + offset + rng.gauss(0.0, sd[last]) for _ in range(shape)]
    if not _is_list(shape) or stage >= last or len(shape) == 0:
        raise ValueError("sizes must have one depth and counts of at least 1")
    return [_draw(c, stage + 1, offset, sd, rng, base) for c in shape]


@_equation("EQ-MEAS-MSA-076")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_depth_reml_study",
    operation="measurement.quality_control.interval_coverage",
)
def nested_depth_reml_study(
    sizes: Any,
    variances: Sequence[float],
    *,
    replications: int = 200,
    level: float = 0.95,
    seed: int = 1,
) -> NestedDepthStudy:
    """Simulate a nested layout of fixed shape and summarise the REML fits.

    Args:
        sizes: Nested lists of reading counts; the leaves are the counts of
            the cells and the depth is the number of stages minus one
            (``[n_1, n_2, ...]`` for two stages, ``[[n_11, n_12], ...]`` for
            three).
        variances: True ``(sigma_1^2, ..., sigma_s^2)``.
        replications: Number of simulated data sets.
        level: Nominal coverage.
        seed: Seed of ``random.Random``.

    Returns:
        Bias and coverage with Monte Carlo standard errors.

    Raises:
        ValueError: If the shape, the variances or the counts are invalid.

    Equation:
        [EQ-MEAS-MSA-076].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    p = _level(level)
    if replications < 2:
        raise ValueError("replications must be at least 2")
    if not _is_list(sizes) or len(sizes) < 2:
        raise ValueError("a nested study needs at least two groups")
    stages = _shape_depth(sizes) + 1
    truth = _check_variances(variances, stages)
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
        data = [_draw(g, 1, 0.0, sd, rng, 10.0) for g in sizes]
        fit = fit_nested_depth_reml(data, level=p)
        for k in range(stages):
            diffs[k].append(fit.estimates[k] - truth[k])
            if names[k] in fit.boundary:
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
    return NestedDepthStudy(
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
