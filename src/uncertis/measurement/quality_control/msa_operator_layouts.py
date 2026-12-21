"""Unbalanced operator layouts of a destructive study and nested layouts of any depth.

Two layouts the balanced modules do not cover.

**Unbalanced operators crossed with batches** (destructive study). Operator
``i`` reads ``n_ij`` different parts of batch ``j``, the counts being any
non-negative integers (a count of zero is a cell that was not run, which
also gives batches nested in operators), with

``y_ijk = mu + O_i + B_j + (OB)_ij + w_ijk``.

The part-to-part variation inside a batch and the repeatability enter only through
``sigma_w^2``, as in
:mod:`uncertis.measurement.quality_control.msa_destructive_operators`. Two estimators
are derived here: restricted maximum likelihood (the restricted likelihood is written
directly on the cell means and the within-cell sum of squares) and an ANOVA-type
estimator in the manner of the fitting-constants method of Henderson (the name only, not
read) whose sums of squares are reductions of nested fixed-effects fits with exact
expectations from traces. Both equal the balanced moment estimators of the existing
module when the layout is balanced and the estimates are not negative.

**Balanced nested layouts with any number of stages.** The expected mean
squares, the method-of-moments components, their exact variances and the
Satterthwaite degrees of freedom of every component, equal to the
three-stage ANOVA of :func:`uncertis.measurement.nested_gauge_study` at
three stages.

References:
    [EQ-MEAS-MSA-060], [EQ-MEAS-MSA-061], [EQ-MEAS-MSA-062],
    [EQ-MEAS-MSA-063], [EQ-MEAS-MSA-064], [EQ-MEAS-MSA-065],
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
from uncertis.measurement.quality_control.msa_intervals import ComponentInterval
from uncertis.measurement.quality_control.msa_nested_destructive import (
    satterthwaite_interval,
)
from uncertis.numerics.linalg import inverse_spd, log_det_spd, lu_solve
from uncertis.stats.distributions import Normal

__all__ = [
    "MultiStageNestedStudy",
    "UnbalancedOperatorAnova",
    "UnbalancedOperatorRemlFit",
    "UnbalancedOperatorSimulation",
    "fit_unbalanced_operator_reml",
    "multistage_expected_mean_squares",
    "multistage_nested_study",
    "simulate_unbalanced_operator_layout",
    "unbalanced_operator_anova",
    "unbalanced_operator_restricted_loglik",
    "unbalanced_operator_score_information",
]

_NORMAL = Normal(0.0, 1.0)
_NAMES = ("operator", "batch", "interaction", "within")
_FLOOR = 1e-9
_MAX_ITER = 400
_TOL = 1e-12
_RANK_TOL = 1e-9

Mat = list[list[float]]


@_equation("EQ-MEAS-MSA-061")
def _level(level: float) -> float:
    """Validate a coverage probability strictly inside ``(0, 1)``.

    Args:
        level: Coverage probability.

    Returns:
        ``level`` as a float.

    Raises:
        ValueError: If ``level`` is not strictly between 0 and 1.

    References:
        [EQ-MEAS-MSA-061]. No mathematical equation is evaluated.

    """
    p = require_finite_real(level, name="level")
    if not 0.0 < p < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    return p


# ------------------------------------------------ unbalanced operator layout


@dataclass(frozen=True)
class _Cells:
    """Cell summaries of an operator-by-batch layout.

    Attributes:
        op: Operator index of each non-empty cell.
        bat: Batch index of each non-empty cell.
        n: Readings in each cell.
        mean: Mean of each cell.
        ssw: Within-cell sum of squares.
        readings: Total number of readings ``N``.
        operators: Number of operators.
        batches: Number of batches.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """

    op: tuple[int, ...]
    bat: tuple[int, ...]
    n: tuple[int, ...]
    mean: tuple[float, ...]
    ssw: float
    readings: int
    operators: int
    batches: int


@_equation("EQ-MEAS-MSA-060")
def _prepare(y: Sequence[Sequence[Sequence[float]]]) -> _Cells:
    """Summarise ``y[i][j]`` (a list of readings, possibly empty) by cell.

    Args:
        y: Readings of operator ``i`` in batch ``j``; every row has the
            same number of batches.

    Returns:
        The cell summaries.

    Raises:
        ValueError: If fewer than two operators or batches have readings,
            a row is short, or a reading is not finite.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    o = len(y)
    if o < 2:
        raise ValueError("an operator layout needs at least two operators")
    b = len(y[0])
    if b < 2:
        raise ValueError("an operator layout needs at least two batches")
    op: list[int] = []
    bat: list[int] = []
    cnt: list[int] = []
    avg: list[float] = []
    ssw = 0.0
    for i, row in enumerate(y):
        if len(row) != b:
            raise ValueError("every operator needs one entry per batch")
        for j, cell in enumerate(row):
            if len(cell) == 0:
                continue
            vals = [require_finite_real(v, name="reading") for v in cell]
            m = math.fsum(vals) / len(vals)
            ssw += math.fsum((v - m) ** 2 for v in vals)
            op.append(i)
            bat.append(j)
            cnt.append(len(vals))
            avg.append(m)
    if len(set(op)) < 2:
        raise ValueError("at least two operators must have readings")
    if len(set(bat)) < 2:
        raise ValueError("at least two batches must have readings")
    ops = sorted(set(op))
    bats = sorted(set(bat))
    return _Cells(
        op=tuple(ops.index(v) for v in op),
        bat=tuple(bats.index(v) for v in bat),
        n=tuple(cnt),
        mean=tuple(avg),
        ssw=ssw,
        readings=sum(cnt),
        operators=len(ops),
        batches=len(bats),
    )


@_equation("EQ-MEAS-MSA-060")
def _structure(cells: _Cells, k: int) -> Mat:
    """Return the cell-level covariance structure matrix of component ``k``.

    Args:
        cells: Cell summaries.
        k: 0 operator, 1 batch, 2 interaction, 3 within.

    Returns:
        ``G_k`` such that the covariance of the cell means is
        ``sum_k sigma_k^2 G_k``.

    Equation:
        [EQ-MEAS-MSA-060].

    References:
        [EQ-MEAS-MSA-060]. Derived here.

    """
    c = len(cells.n)
    if k == 0:
        return [
            [1.0 if cells.op[a] == cells.op[d] else 0.0 for d in range(c)]
            for a in range(c)
        ]
    if k == 1:
        return [
            [1.0 if cells.bat[a] == cells.bat[d] else 0.0 for d in range(c)]
            for a in range(c)
        ]
    if k == 2:
        return [[1.0 if a == d else 0.0 for d in range(c)] for a in range(c)]
    return [[1.0 / cells.n[a] if a == d else 0.0 for d in range(c)] for a in range(c)]


@_equation("EQ-MEAS-MSA-060")
def _covariance(cells: _Cells, var: Sequence[float]) -> tuple[tuple[float, ...], ...]:
    """Return the covariance of the cell means for the four variances.

    Args:
        cells: Cell summaries.
        var: Variances in the order operator, batch, interaction, within.

    Returns:
        ``G = sum_k var_k G_k`` as a tuple matrix.

    Equation:
        [EQ-MEAS-MSA-060].

    References:
        [EQ-MEAS-MSA-060]. Derived here.

    """
    c = len(cells.n)
    rows = []
    for a in range(c):
        row = []
        for d in range(c):
            v = 0.0
            if cells.op[a] == cells.op[d]:
                v += var[0]
            if cells.bat[a] == cells.bat[d]:
                v += var[1]
            if a == d:
                v += var[2] + var[3] / cells.n[a]
            row.append(v)
        rows.append(tuple(row))
    return tuple(rows)


@_equation("EQ-MEAS-MSA-060")
def _check_var(cells: _Cells, variances: Sequence[float]) -> list[float]:
    """Validate the four variances.

    Args:
        cells: Cell summaries.
        variances: Operator, batch, interaction and within variances.

    Returns:
        The variances as floats.

    Raises:
        ValueError: If there are not four, one is negative or not finite, or
            the within variance is not positive while a cell has two readings.

    References:
        [EQ-MEAS-MSA-060]. No mathematical equation is evaluated.

    """
    if len(variances) != 4:
        raise ValueError(
            "four variances are required: operator, batch, interaction, within"
        )
    var = [require_finite_real(v, name="variance") for v in variances]
    if any(v < 0.0 for v in var):
        raise ValueError("variances must be non-negative")
    if cells.readings > len(cells.n) and not var[3] > 0.0:
        raise ValueError("the within variance must be positive")
    return var


@_equation("EQ-MEAS-MSA-060")
def _gls(cells: _Cells, var: Sequence[float]) -> tuple[Mat, list[float], float, Mat]:
    """Return ``G^-1``, ``w = G^-1 1``, ``s = 1' G^-1 1`` and ``P``.

    Args:
        cells: Cell summaries.
        var: Four variances.

    Returns:
        The inverse covariance of the cell means, its row sums, their total
        and ``P = G^-1 - w w' / s``.

    Raises:
        ValueError: If ``G`` is not positive definite.

    Equation:
        [EQ-MEAS-MSA-060].

    References:
        [EQ-MEAS-MSA-060]. Derived here.

    """
    ginv = [list(r) for r in inverse_spd(_covariance(cells, var))]
    w = [sum(r) for r in ginv]
    s = sum(w)
    p = [[ginv[a][d] - w[a] * w[d] / s for d in range(len(w))] for a in range(len(w))]
    return ginv, w, s, p


@_equation("EQ-MEAS-MSA-060")
def _loglik(cells: _Cells, var: Sequence[float]) -> float:
    """Evaluate the restricted log-likelihood on the cell summaries.

    Args:
        cells: Cell summaries.
        var: Four variances.

    Returns:
        The restricted log-likelihood including its constant.

    Equation:
        [EQ-MEAS-MSA-060].

    References:
        [EQ-MEAS-MSA-060]. Derived here.

    """
    logdet = log_det_spd(_covariance(cells, var))
    ginv, w, s, _ = _gls(cells, var)
    mu = sum(wi * m for wi, m in zip(w, cells.mean, strict=True)) / s
    r = [m - mu for m in cells.mean]
    quad = sum(r[a] * ginv[a][d] * r[d] for a in range(len(r)) for d in range(len(r)))
    big_n = cells.readings
    c = len(cells.n)
    within = 0.0
    if big_n > c:
        within = -0.5 * (big_n - c) * math.log(var[3]) - cells.ssw / (2.0 * var[3])
    const = -0.5 * (big_n - 1) * math.log(2.0 * math.pi)
    return (
        const
        + within
        - 0.5 * (logdet + math.fsum(math.log(v) for v in cells.n) + math.log(s) + quad)
    )


@_equation("EQ-MEAS-MSA-060")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.unbalanced_operator_restricted_loglik",
    operation="stats.likelihood.restricted_loglik",
)
def unbalanced_operator_restricted_loglik(
    y: Sequence[Sequence[Sequence[float]]], variances: Sequence[float]
) -> float:
    """Return the restricted log-likelihood of an unbalanced operator layout.

    With cell means ``ybar_c`` of ``n_c`` readings, ``N`` readings in ``C``
    cells and ``SSW`` the within-cell sum of squares, the restricted
    likelihood splits, derived here, into the within-cell contrasts
    (``N - C`` independent normal variables of variance ``sigma_w^2``) and
    the contrasts of the cell
    means with covariance ``G = sigma_O^2 Z_O Z_O' + sigma_B^2 Z_B Z_B' +
    sigma_OB^2 I + sigma_w^2 diag(1 / n_c)``:

    ``l_R = -(N - 1) log(2 pi) / 2 - (N - C) log(sigma_w^2) / 2 -
    SSW / (2 sigma_w^2) - [log|G| + sum_c log n_c + log(1'G^-1 1) +
    r'G^-1 r] / 2``, ``r = ybar - mu_hat 1``. This is the likelihood
    integrated over the mean with a flat prior, the convention of
    :func:`uncertis.measurement.nested_restricted_loglik`.

    Args:
        y: ``y[i][j]`` the readings of operator ``i`` in batch ``j``; the
            lists may differ in length and may be empty.
        variances: ``(operator, batch, interaction, within)``, non-negative,
            the within variance positive when any cell has two readings.

    Returns:
        The restricted log-likelihood, constant included.

    Raises:
        ValueError: If the layout or the variances are invalid, or the
            covariance of the cell means is not positive definite.

    Equation:
        [EQ-MEAS-MSA-060].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    cells = _prepare(y)
    return _loglik(cells, _check_var(cells, variances))


@_equation("EQ-MEAS-MSA-061")
def _times_structure(p: Mat, cells: _Cells, k: int) -> Mat:
    """Return ``P G_k`` using the group structure of ``G_k``.

    Args:
        p: Square matrix on the cells.
        cells: Cell summaries.
        k: 0 operator, 1 batch, 2 interaction, 3 within.

    Returns:
        The product, computed in ``O(C^2)`` from the group sums of the
        columns of ``p`` (``G_0`` and ``G_1`` are group indicators, ``G_2``
        the identity and ``G_3 = diag(1 / n_c)``).

    Equation:
        [EQ-MEAS-MSA-061].

    References:
        [EQ-MEAS-MSA-061]. Derived here.

    """
    c = len(cells.n)
    if k == 2:
        return [list(r) for r in p]
    if k == 3:
        return [[p[a][d] / cells.n[d] for d in range(c)] for a in range(c)]
    keys = cells.op if k == 0 else cells.bat
    out = []
    for a in range(c):
        sums: dict[int, float] = {}
        for t in range(c):
            sums[keys[t]] = sums.get(keys[t], 0.0) + p[a][t]
        out.append([sums[keys[d]] for d in range(c)])
    return out


@_equation("EQ-MEAS-MSA-061")
def _score_information(cells: _Cells, var: Sequence[float]) -> tuple[list[float], Mat]:
    """Return the REML score and expected information for the four variances.

    Args:
        cells: Cell summaries.
        var: Four variances.

    Returns:
        The score and information matrix with respect to the variances.

    Equation:
        [EQ-MEAS-MSA-061].

    References:
        [EQ-MEAS-MSA-061]. Derived here.

    """
    _, _, _, p = _gls(cells, var)
    c = len(cells.n)
    py = [sum(p[a][d] * cells.mean[d] for d in range(c)) for a in range(c)]
    pg = [_times_structure(p, cells, k) for k in range(4)]
    score: list[float] = []
    for k in range(4):
        # y' P G_k P y with G_k a group indicator, the identity or diag(1/n)
        if k < 2:
            keys = cells.op if k == 0 else cells.bat
            sums: dict[int, float] = {}
            for a in range(c):
                sums[keys[a]] = sums.get(keys[a], 0.0) + py[a]
            quad = math.fsum(v * v for v in sums.values())
        elif k == 2:
            quad = math.fsum(v * v for v in py)
        else:
            quad = math.fsum(py[a] * py[a] / cells.n[a] for a in range(c))
        score.append(0.5 * (quad - sum(pg[k][a][a] for a in range(c))))
    info = [[0.0] * 4 for _ in range(4)]
    for k in range(4):
        for m in range(k, 4):
            val = 0.5 * sum(
                pg[k][a][d] * pg[m][d][a] for a in range(c) for d in range(c)
            )
            info[k][m] = info[m][k] = val
    extra = cells.readings - c
    if extra > 0:
        score[3] += -0.5 * extra / var[3] + 0.5 * cells.ssw / var[3] ** 2
        info[3][3] += 0.5 * extra / var[3] ** 2
    return score, info


@_equation("EQ-MEAS-MSA-061")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.unbalanced_operator_score_information",
    operation="stats.likelihood.score_information",
)
def unbalanced_operator_score_information(
    y: Sequence[Sequence[Sequence[float]]], variances: Sequence[float]
) -> tuple[list[float], list[list[float]]]:
    """Return the REML score and expected information of the four variances.

    With ``P = G^-1 - G^-1 1 1' G^-1 / (1'G^-1 1)`` on the cell means and
    ``G_k`` the structure matrices, derived here: the score of the cell part
    is ``(ybar' P G_k P ybar - tr(P G_k)) / 2`` and the information
    ``tr(P G_k P G_l) / 2``; the within-cell part adds
    ``-(N - C) / (2 sigma_w^2) + SSW / (2 sigma_w^4)`` to the score of the
    within variance and ``(N - C) / (2 sigma_w^4)`` to its information. All
    derivatives are with respect to the variances themselves.

    Args:
        y: ``y[i][j]`` the readings of operator ``i`` in batch ``j``.
        variances: ``(operator, batch, interaction, within)``.

    Returns:
        The score (length four) and the symmetric information matrix.

    Raises:
        ValueError: If the layout or the variances are invalid.

    Equation:
        [EQ-MEAS-MSA-061].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    cells = _prepare(y)
    return _score_information(cells, _check_var(cells, variances))


@_equation("EQ-MEAS-MSA-061")
def _check_identified(cells: _Cells, free: Sequence[int]) -> None:
    """Refuse a layout in which the free components are not identified.

    The components are separately identified from the covariance of the cell
    means only if the structure matrices ``G_k`` are linearly independent;
    this is tested by a Cholesky factorization of the Gram matrix
    ``tr(G_k G_l)``.

    Args:
        cells: Cell summaries.
        free: Indices of the components in the model.

    Raises:
        ValueError: If the structure matrices are linearly dependent.

    Equation:
        [EQ-MEAS-MSA-061].

    References:
        [EQ-MEAS-MSA-061]. Derived here.

    """
    # the within variance is also identified by the within-cell sum of squares
    use = [k for k in free if k != 3 or cells.readings == len(cells.n)]
    mats = [_structure(cells, k) for k in use]
    size = len(mats)
    gram = [
        [
            sum(
                x * z
                for r, s in zip(mats[i], mats[j], strict=True)
                for x, z in zip(r, s, strict=True)
            )
            for j in range(size)
        ]
        for i in range(size)
    ]
    rows: list[list[float]] = []
    for i in range(size):
        cur: list[float] = []
        for j in range(i):
            cur.append(
                (gram[i][j] - sum(a * b for a, b in zip(cur, rows[j][:j], strict=True)))
                / rows[j][j]
            )
        rem = gram[i][i] - sum(a * a for a in cur)
        if rem <= 1e-10 * gram[i][i]:
            raise ValueError(
                "the variance components are not separately identified by the "
                "cells present (a batch read by one operator only confounds "
                "the batch and interaction components); leave the interaction out"
            )
        cur.append(math.sqrt(rem))
        rows.append(cur)


@_equation("EQ-MEAS-MSA-061")
def _start(cells: _Cells, free: Sequence[int]) -> list[float]:
    """Return starting variances from the within-cell and cell-mean spread.

    Args:
        cells: Cell summaries.
        free: Indices of the components that may be positive.

    Returns:
        Positive starting variances (zero for components not free).

    Raises:
        ValueError: If all readings are equal.

    References:
        [EQ-MEAS-MSA-061]. No mathematical equation is evaluated.

    """
    c = len(cells.n)
    mu = sum(n * m for n, m in zip(cells.n, cells.mean, strict=True)) / cells.readings
    total = (
        math.fsum(n * (m - mu) ** 2 for n, m in zip(cells.n, cells.mean, strict=True))
        + cells.ssw
    ) / max(cells.readings - 1, 1)
    if total <= 0.0:
        raise ValueError("all readings are equal; no variance can be estimated")
    pooled = cells.ssw / (cells.readings - c) if cells.readings > c else 0.0
    e0 = pooled if pooled > 0.0 else 0.2 * total
    rest = max(total - e0, 0.1 * total) / max(len(free) - 1, 1)
    var = [0.0] * 4
    for k in free:
        var[k] = rest
    var[3] = e0
    return var


@_equation("EQ-MEAS-MSA-061")
def _solve_free(
    cells: _Cells, var: list[float], free: list[int], floor: float
) -> tuple[list[float], int, bool, bool]:
    """Run Fisher scoring on the log variances of the free components.

    Args:
        cells: Cell summaries.
        var: Starting variances.
        free: Indices of the components that may move.
        floor: Smallest variance allowed.

    Returns:
        The variances, the iterations, whether the update fell below the
        tolerance and whether a free component reached the floor.

    Equation:
        [EQ-MEAS-MSA-061].

    References:
        [EQ-MEAS-MSA-061]. Derived here.

    """
    var = list(var)
    theta = {k: math.log(max(var[k], floor)) for k in free}
    for k in free:
        var[k] = math.exp(theta[k])
    current = _loglik(cells, var)
    for it in range(1, _MAX_ITER + 1):
        score, info = _score_information(cells, var)
        grad = [score[k] * var[k] for k in free]
        mat = tuple(tuple(info[k][m] * var[k] * var[m] for m in free) for k in free)
        try:
            inv = inverse_spd(mat)
        except ValueError:
            return var, it, False, False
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
            value = _loglik(cells, trial)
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
            return var, it, False, True
        if moved < _TOL:
            return var, it, True, False
    return var, _MAX_ITER, False, False


@dataclass(frozen=True)
class UnbalancedOperatorRemlFit:
    """REML fit of an unbalanced operator-by-batch destructive layout.

    Attributes:
        names: ``operator``, ``batch``, ``interaction``, ``within``.
        estimates: REML variances by name (zero on the boundary or when the
            interaction is left out of the model).
        boundary: Names of components estimated at zero (an interaction
            left out of the model is not listed).
        lower: Lower end of the Wald interval by name (``nan`` when none).
        upper: Upper end of the Wald interval by name.
        log_se: Standard error of the log variance by name.
        total: Sum of the four variances.
        total_interval: Wald interval of the total, ``(nan, nan)`` when
            the information is singular.
        mean: GLS mean of the cell means.
        mean_se: Standard error of the mean at the estimates.
        loglik: Restricted log-likelihood at the estimates.
        level: Coverage of the intervals.
        readings: Number of readings.
        cells: Number of non-empty cells.
        iterations: Fisher-scoring iterations in total.
        converged: Whether the last pass met the tolerance.
        notes: Remarks on boundaries and singular information.

    References:
        [EQ-MEAS-MSA-061].

    """

    names: tuple[str, ...]
    estimates: dict[str, float]
    boundary: tuple[str, ...]
    lower: dict[str, float]
    upper: dict[str, float]
    log_se: dict[str, float]
    total: float
    total_interval: tuple[float, float]
    mean: float
    mean_se: float
    loglik: float
    level: float
    readings: int
    cells: int
    iterations: int
    converged: bool
    notes: tuple[str, ...]


@_equation("EQ-MEAS-MSA-060")
@_equation("EQ-MEAS-MSA-061")
@_source("REF-PATTERSON-THOMPSON-1971", where=None, relation="background")
@_scientific_method(
    "uncertis.fit_unbalanced_operator_reml",
    operation="measurement.gauge.variance_component_fit",
)
def fit_unbalanced_operator_reml(
    y: Sequence[Sequence[Sequence[float]]],
    *,
    include_interaction: bool = True,
    level: float = 0.95,
) -> UnbalancedOperatorRemlFit:
    """Fit an unbalanced operator-by-batch destructive layout by REML.

    The log variances are moved by Fisher scoring with the expected REML
    information of :func:`unbalanced_operator_score_information` and step
    halving on :func:`unbalanced_operator_restricted_loglik`. A component
    that reaches ``1e-9`` of the total is fixed at zero and released only
    if its score at zero is positive. The Wald interval of a free variance
    is ``exp(log v +- z se)`` with ``se`` from the inverse information on
    the log scale. With every cell of equal size and every cell present, and
    no estimate on the boundary, the estimates equal the moment estimators
    of :func:`uncertis.measurement.destructive_operator_study`.

    With every batch read by one operator only, the batch and interaction
    components cannot be separated and the fit is refused; leave the
    interaction out (``include_interaction=False``) to fit batches nested
    in operators.

    Args:
        y: ``y[i][j]`` the readings of operator ``i`` in batch ``j``; the
            lists may differ in length and may be empty.
        include_interaction: Whether the operator-by-batch component is in
            the model. When false it is fixed at zero.
        level: Coverage of the Wald intervals.

    Returns:
        The estimates, intervals and diagnostics.

    Raises:
        ValueError: If the layout is too small, there are as many cells as
            readings with the interaction in the model, the components are
            not separately identified, all readings are equal, or the level
            is invalid.

    Equation:
        [EQ-MEAS-MSA-060], [EQ-MEAS-MSA-061].

    References:
        [REF-PATTERSON-THOMPSON-1971] (named, not read for this record).

    """
    p = _level(level)
    cells = _prepare(y)
    c = len(cells.n)
    if include_interaction and cells.readings <= c:
        raise ValueError(
            "with one reading per cell the interaction and the within "
            "variance are not separable; leave the interaction out"
        )
    free = [0, 1, 2, 3] if include_interaction else [0, 1, 3]
    _check_identified(cells, free)
    var = _start(cells, free)
    scale = math.fsum(var)
    floor = _FLOOR * scale
    zero: list[int] = []
    notes: list[str] = []
    total_iter = 0
    converged = False
    movable_pool = [k for k in free if k != 3]
    for _ in range(2 * len(free) + 2):
        for k in zero:
            var[k] = 0.0
        var, used, converged, hit = _solve_free(cells, var, free, floor)
        total_iter += used
        if hit:
            at_floor = [k for k in free if var[k] <= floor * (1.0 + 1e-6)]
            movable = [k for k in at_floor if k in movable_pool]
            if not movable:
                notes.append("the within variance reached the floor; no interval")
                break
            for k in movable:
                free.remove(k)
                zero.append(k)
            continue
        released = False
        if zero:
            score, _ = _score_information(cells, var)
            top = max(abs(x) for x in [*score, 1.0])
            for k in list(zero):
                if score[k] > 1e-9 * top:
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
    score, info = _score_information(cells, var)
    lower = {n: math.nan for n in _NAMES}
    upper = {n: math.nan for n in _NAMES}
    log_se = {n: math.nan for n in _NAMES}
    total = math.fsum(var)
    total_interval = (math.nan, math.nan)
    z = _NORMAL.quantile(0.5 + p / 2.0)
    try:
        sub = tuple(tuple(info[i][j] for j in free) for i in free)
        cov = inverse_spd(sub)
        for pos, k in enumerate(free):
            se = math.sqrt(cov[pos][pos]) / var[k]
            log_se[_NAMES[k]] = se
            lower[_NAMES[k]], upper[_NAMES[k]] = _wald(var[k], se, z)
        vt = math.fsum(cov[i][j] for i in range(len(free)) for j in range(len(free)))
        total_interval = _wald(total, math.sqrt(vt) / total, z)
    except ValueError:
        notes.append("the information matrix is singular; no interval")
    if zero:
        notes.append(
            "boundary estimate (zero) for "
            + ", ".join(_NAMES[k] for k in zero)
            + ": the other intervals are conditional on it"
        )
    _, w, s, _ = _gls(cells, var)
    mean = sum(wi * m for wi, m in zip(w, cells.mean, strict=True)) / s
    return UnbalancedOperatorRemlFit(
        names=_NAMES,
        estimates={n: var[k] for k, n in enumerate(_NAMES)},
        boundary=tuple(_NAMES[k] for k in sorted(zero)),
        lower=lower,
        upper=upper,
        log_se=log_se,
        total=total,
        total_interval=total_interval,
        mean=mean,
        mean_se=1.0 / math.sqrt(s),
        loglik=_loglik(cells, var),
        level=p,
        readings=cells.readings,
        cells=c,
        iterations=total_iter,
        converged=converged,
        notes=tuple(notes),
    )


# ------------------------------------------------------- ANOVA-type estimator


@_equation("EQ-MEAS-MSA-062")
def _orthonormal(columns: Sequence[Sequence[float]]) -> Mat:
    """Return an orthonormal basis of the span of the columns.

    Modified Gram-Schmidt with a relative tolerance: a column whose residual
    norm is below ``1e-9`` of its own norm is dropped.

    Args:
        columns: Vectors of equal length.

    Returns:
        The orthonormal vectors (as rows).

    References:
        [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

    """
    basis: Mat = []
    for col in columns:
        v = list(col)
        norm0 = math.sqrt(sum(t * t for t in v))
        if norm0 == 0.0:
            continue
        for _ in range(2):
            for q in basis:
                dot = sum(a * b for a, b in zip(q, v, strict=True))
                v = [a - dot * b for a, b in zip(v, q, strict=True)]
        norm = math.sqrt(sum(t * t for t in v))
        if norm > _RANK_TOL * norm0:
            basis.append([t / norm for t in v])
    return basis


@_equation("EQ-MEAS-MSA-062")
def _model_basis(cells: _Cells, terms: Sequence[str]) -> Mat:
    """Return the weighted orthonormal basis of a fixed-effects model.

    Args:
        cells: Cell summaries.
        terms: Any of ``"O"``, ``"B"`` and ``"OB"``; the intercept is always
            included.

    Returns:
        The orthonormal basis of the column space of the design, each
        column scaled by ``sqrt(n_c)``.

    References:
        [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

    """
    c = len(cells.n)
    root = [math.sqrt(n) for n in cells.n]
    cols: list[list[float]] = [list(root)]
    if "O" in terms:
        for i in range(cells.operators):
            cols.append([root[a] if cells.op[a] == i else 0.0 for a in range(c)])
    if "B" in terms:
        for j in range(cells.batches):
            cols.append([root[a] if cells.bat[a] == j else 0.0 for a in range(c)])
    if "OB" in terms:
        for d in range(c):
            cols.append([root[a] if a == d else 0.0 for a in range(c)])
    return _orthonormal(cols)


@_equation("EQ-MEAS-MSA-062")
def _weighted_structure(cells: _Cells, k: int) -> Mat:
    """Return ``H_k = N^(1/2) G_k N^(1/2)``, the covariance of ``u`` per unit.

    Args:
        cells: Cell summaries.
        k: 0 operator, 1 batch, 2 interaction.

    Returns:
        The matrix whose multiple ``sigma_k^2`` is the contribution of the
        component to the covariance of ``u_c = sqrt(n_c) ybar_c``.

    Equation:
        [EQ-MEAS-MSA-062].

    References:
        [EQ-MEAS-MSA-062]. Derived here.

    """
    g = _structure(cells, k)
    root = [math.sqrt(n) for n in cells.n]
    c = len(root)
    return [[root[a] * g[a][d] * root[d] for d in range(c)] for a in range(c)]


@_equation("EQ-MEAS-MSA-062")
def _trace(basis: Mat, h: Mat) -> float:
    """Return ``tr(Q Q' H)`` for the orthonormal rows ``Q``.

    Args:
        basis: Orthonormal vectors.
        h: Square matrix.

    Returns:
        The sum of ``q' H q`` over the basis.

    References:
        [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

    """
    total = 0.0
    for q in basis:
        for a, qa in enumerate(q):
            total += qa * sum(h[a][d] * q[d] for d in range(len(q)))
    return total


@_equation("EQ-MEAS-MSA-062")
def _reduction(basis: Mat, u: Sequence[float]) -> float:
    """Return ``u' Q Q' u`` for the orthonormal rows ``Q``.

    Args:
        basis: Orthonormal vectors.
        u: Vector.

    Returns:
        The squared length of the projection of ``u``.

    References:
        [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

    """
    return math.fsum(sum(a * b for a, b in zip(q, u, strict=True)) ** 2 for q in basis)


@dataclass(frozen=True)
class UnbalancedOperatorAnova:
    """ANOVA-type estimates of an unbalanced operator-by-batch layout.

    Attributes:
        terms: Names of the sums of squares in order (``"O"``, ``"B"``,
            ``"OB"`` when the interaction is in the model, and ``"E"``).
        sums_of_squares: Reduction in sum of squares of each term.
        degrees_of_freedom: Rank difference of each term (for ``"E"`` the
            within degrees of freedom plus any lack of fit).
        coefficients: For each term, the coefficients of ``operator``,
            ``batch``, ``interaction`` and ``within`` in its expected value.
        components: Moment estimates (unconstrained) by component name.
        negative_components: Names of negative estimates.
        total: Sum of the components.
        readings: Number of readings.
        cells: Number of non-empty cells.

    References:
        [EQ-MEAS-MSA-062].

    """

    terms: tuple[str, ...]
    sums_of_squares: dict[str, float]
    degrees_of_freedom: dict[str, int]
    coefficients: dict[str, dict[str, float]]
    components: dict[str, float]
    negative_components: tuple[str, ...]
    total: float
    readings: int
    cells: int


@_equation("EQ-MEAS-MSA-062")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.unbalanced_operator_anova",
    operation="measurement.gauge.variance_component_anova",
)
def unbalanced_operator_anova(
    y: Sequence[Sequence[Sequence[float]]], *, include_interaction: bool = True
) -> UnbalancedOperatorAnova:
    """Estimate the components of an unbalanced layout by reductions of squares.

    The sums of squares are those of the fitting-constants method of
    Henderson (named, not read; the construction is derived here): the
    operator term is the reduction of the fit of operators and batches over
    the fit of batches alone, the batch term the reverse, the interaction
    term the reduction of the cell-means model over the additive one, and
    the error term is the within-cell sum of squares. Their expectations
    are exact (derived here): for the projection difference ``A`` on the
    weighted cell means ``u_c = sqrt(n_c) ybar_c``,
    ``E(u'Au) = sum_k sigma_k^2 tr(A H_k) + sigma_w^2 rank(A)`` with
    ``H_k`` the weighted structure matrices. Equating each sum of squares
    to its expectation gives a square linear system for the components.
    When the interaction is left out, the error term is the within-cell
    sum of squares plus the lack of fit of the additive model. For a
    balanced layout the system is triangular and returns the moment
    estimators of :func:`uncertis.measurement.destructive_operator_study`.

    Args:
        y: ``y[i][j]`` the readings of operator ``i`` in batch ``j``.
        include_interaction: Whether the interaction is in the model.

    Returns:
        The sums of squares, coefficients and unconstrained components.

    Raises:
        ValueError: If the layout is too small or the system is singular
            (a component is not estimable from the cells present).

    Equation:
        [EQ-MEAS-MSA-062].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992] (not read for this record).

    """
    cells = _prepare(y)
    c = len(cells.n)
    if include_interaction and cells.readings <= c:
        raise ValueError(
            "with one reading per cell the interaction and the within "
            "variance are not separable; leave the interaction out"
        )
    root = [math.sqrt(n) for n in cells.n]
    u = [r * m for r, m in zip(root, cells.mean, strict=True)]
    h = [_weighted_structure(cells, k) for k in range(3)]
    q_ob = _model_basis(cells, ("O", "B"))
    q_o = _model_basis(cells, ("O",))
    q_b = _model_basis(cells, ("B",))
    rows: list[list[float]] = []
    rhs: list[float] = []
    terms: list[str] = []
    dof: dict[str, int] = {}
    ss: dict[str, float] = {}

    def add(term: str, hi: Mat, lo: Mat | None) -> None:
        """Append the equation of one reduction.

        Args:
            term: Name of the term.
            hi: Basis of the larger model.
            lo: Basis of the smaller model, or ``None`` for the error term
                (the orthogonal complement of ``hi``).

        References:
            [EQ-MEAS-MSA-062]. No mathematical equation is evaluated.

        """
        if lo is None:
            trace = [-_trace(hi, h[k]) for k in range(3)]
            full = [sum(h[k][a][a] for a in range(c)) for k in range(3)]
            trace = [f + t for f, t in zip(full, trace, strict=True)]
            rank = c - len(hi)
            value = math.fsum(t * t for t in u) - _reduction(hi, u)
        else:
            trace = [_trace(hi, h[k]) - _trace(lo, h[k]) for k in range(3)]
            rank = len(hi) - len(lo)
            value = _reduction(hi, u) - _reduction(lo, u)
        terms.append(term)
        dof[term] = rank
        ss[term] = value
        rows.append([*trace, float(rank)])
        rhs.append(value)

    add("O", q_ob, q_b)
    add("B", q_ob, q_o)
    if include_interaction:
        full_basis = [[1.0 if a == d else 0.0 for a in range(c)] for d in range(c)]
        add("OB", full_basis, q_ob)
        # error term: the within-cell sum of squares only
        terms.append("E")
        dof["E"] = cells.readings - c
        ss["E"] = cells.ssw
        rows.append([0.0, 0.0, 0.0, float(cells.readings - c)])
        rhs.append(cells.ssw)
        keep = [0, 1, 2, 3]
    else:
        add("E", q_ob, None)
        dof["E"] += cells.readings - c
        ss["E"] += cells.ssw
        rows[-1][3] += float(cells.readings - c)
        rhs[-1] += cells.ssw
        keep = [0, 1, 3]
    system = tuple(tuple(r[k] for k in keep) for r in rows)
    try:
        sol = lu_solve(system, tuple(rhs))
    except ValueError as exc:
        raise ValueError(
            "the components are not estimable from the cells present"
        ) from exc
    comp = dict.fromkeys(_NAMES, 0.0)
    for k, v in zip(keep, sol, strict=True):
        comp[_NAMES[k]] = v
    coeff = {t: {_NAMES[k]: rows[i][k] for k in keep} for i, t in enumerate(terms)}
    negative = tuple(n for n in _NAMES if comp[n] < 0.0)
    return UnbalancedOperatorAnova(
        terms=tuple(terms),
        sums_of_squares=ss,
        degrees_of_freedom=dof,
        coefficients=coeff,
        components=comp,
        negative_components=negative,
        total=math.fsum(comp.values()),
        readings=cells.readings,
        cells=c,
    )


# ------------------------------------------------------------- simulation


@dataclass(frozen=True)
class UnbalancedOperatorSimulation:
    """Seeded bias and coverage of the estimators of an unbalanced layout.

    Attributes:
        truth: The four true variances by name.
        replications: Data sets simulated.
        reml_mean: Mean REML estimate by name.
        reml_se: Monte Carlo standard error of each mean.
        anova_mean: Mean ANOVA-type estimate by name.
        anova_se: Monte Carlo standard error of each mean.
        coverage: Fraction of the data sets whose REML Wald interval
            covered the truth, among those with an interval.
        intervals: Number of data sets with an interval for each name.
        boundary: Number of data sets with the component on the boundary.
        failures: Data sets in which the fit raised an error.
        seed: Seed of the generator.

    References:
        [EQ-MEAS-MSA-065].

    """

    truth: dict[str, float]
    replications: int
    reml_mean: dict[str, float]
    reml_se: dict[str, float]
    anova_mean: dict[str, float]
    anova_se: dict[str, float]
    coverage: dict[str, float]
    intervals: dict[str, int]
    boundary: dict[str, int]
    failures: int
    seed: int


@_equation("EQ-MEAS-MSA-065")
def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean and the standard error of the mean.

    Args:
        values: At least two numbers.

    Returns:
        The mean and ``sd / sqrt(n)``.

    References:
        [EQ-MEAS-MSA-065]. No mathematical equation is evaluated.

    """
    n = len(values)
    m = math.fsum(values) / n
    var = math.fsum((v - m) ** 2 for v in values) / (n - 1)
    return m, math.sqrt(var / n)


@_equation("EQ-MEAS-MSA-061")
@_equation("EQ-MEAS-MSA-062")
@_equation("EQ-MEAS-MSA-065")
@_scientific_method(
    "uncertis.simulate_unbalanced_operator_layout",
    operation="measurement.quality_control.interval_coverage",
)
def simulate_unbalanced_operator_layout(
    counts: Sequence[Sequence[int]],
    *,
    operator: float,
    batch: float,
    interaction: float,
    within: float,
    replications: int = 200,
    seed: int = 1,
    level: float = 0.95,
    include_interaction: bool = True,
) -> UnbalancedOperatorSimulation:
    """Simulate an unbalanced layout and average both estimators.

    Args:
        counts: ``counts[i][j]`` readings of operator ``i`` in batch ``j``.
        operator: ``sigma_O^2``.
        batch: ``sigma_B^2``.
        interaction: ``sigma_OB^2`` (zero when the interaction is left out).
        within: ``sigma_w^2``.
        replications: Number of simulated data sets.
        seed: Seed of ``random.Random``.
        level: Coverage of the REML Wald intervals.
        include_interaction: Whether the fits include the interaction.

    Returns:
        The means with their Monte Carlo standard errors and the coverage
        of the REML Wald intervals.

    Raises:
        ValueError: If a variance is negative, the layout is invalid, or
            fewer than two replications are asked for.

    Equation:
        [EQ-MEAS-MSA-065].

    References:
        [EQ-MEAS-MSA-061], [EQ-MEAS-MSA-062].

    """
    if replications < 2:
        raise ValueError("replications must be at least 2")
    truth_v = [operator, batch, interaction, within]
    if any(v < 0.0 for v in truth_v):
        raise ValueError("variances must be non-negative")
    if not include_interaction and interaction != 0.0:
        raise ValueError("the interaction variance must be 0 when it is left out")
    sd = [math.sqrt(v) for v in truth_v]
    rng = random.Random(seed)
    o = len(counts)
    b = len(counts[0])
    reml: dict[str, list[float]] = {n: [] for n in _NAMES}
    anova: dict[str, list[float]] = {n: [] for n in _NAMES}
    hit = dict.fromkeys(_NAMES, 0)
    have = dict.fromkeys(_NAMES, 0)
    edge = dict.fromkeys(_NAMES, 0)
    failures = 0
    for _ in range(replications):
        eo = [rng.gauss(0.0, sd[0]) for _ in range(o)]
        eb = [rng.gauss(0.0, sd[1]) for _ in range(b)]
        y = []
        for i in range(o):
            row = []
            for j in range(b):
                shared = 5.0 + eo[i] + eb[j] + rng.gauss(0.0, sd[2])
                row.append(
                    [shared + rng.gauss(0.0, sd[3]) for _ in range(counts[i][j])]
                )
            y.append(row)
        try:
            fit = fit_unbalanced_operator_reml(
                y, include_interaction=include_interaction, level=level
            )
            an = unbalanced_operator_anova(y, include_interaction=include_interaction)
        except ValueError:
            failures += 1
            continue
        for k, n in enumerate(_NAMES):
            if k == 2 and not include_interaction:
                continue
            reml[n].append(fit.estimates[n])
            anova[n].append(an.components[n])
            if n in fit.boundary:
                edge[n] += 1
            lo, hi = fit.lower[n], fit.upper[n]
            if not math.isnan(lo):
                have[n] += 1
                if lo <= truth_v[k] <= hi:
                    hit[n] += 1
    names = [n for k, n in enumerate(_NAMES) if include_interaction or k != 2]
    if min(len(reml[n]) for n in names) < 2:
        raise ValueError("too many fits failed to summarise")
    r_stats = {n: _mean_se(reml[n]) for n in names}
    a_stats = {n: _mean_se(anova[n]) for n in names}
    return UnbalancedOperatorSimulation(
        truth=dict(zip(_NAMES, truth_v, strict=True)),
        replications=replications,
        reml_mean={n: r_stats[n][0] for n in names},
        reml_se={n: r_stats[n][1] for n in names},
        anova_mean={n: a_stats[n][0] for n in names},
        anova_se={n: a_stats[n][1] for n in names},
        coverage={n: hit[n] / have[n] if have[n] else math.nan for n in names},
        intervals={n: have[n] for n in names},
        boundary={n: edge[n] for n in names},
        failures=failures,
        seed=seed,
    )


# ------------------------------------------- balanced nested layouts, any depth


@_equation("EQ-MEAS-MSA-063")
def _stage_constants(sizes: Sequence[int]) -> tuple[list[int], list[int]]:
    """Return the coefficients ``c_l`` and degrees of freedom ``nu_l``.

    Args:
        sizes: Numbers ``a_1, ..., a_s`` of units at each stage.

    Returns:
        ``c_l = a_(l+1) ... a_s`` (1 for the last stage) and
        ``nu_l = a_1 ... a_(l-1) (a_l - 1)`` for ``l = 1, ..., s``.

    Raises:
        ValueError: If fewer than two stages are given or a size is below 2.

    Equation:
        [EQ-MEAS-MSA-063].

    References:
        [EQ-MEAS-MSA-063]. Derived here.

    """
    s = len(sizes)
    if s < 2:
        raise ValueError("a nested layout needs at least two stages")
    if any(int(a) != a or a < 2 for a in sizes):
        raise ValueError("every stage needs an integer size of at least 2")
    coef = [1] * s
    for stage in range(s - 2, -1, -1):
        coef[stage] = coef[stage + 1] * int(sizes[stage + 1])
    dof = []
    groups = 1
    for a in sizes:
        dof.append(groups * (int(a) - 1))
        groups *= int(a)
    return coef, dof


@_equation("EQ-MEAS-MSA-063")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.multistage_expected_mean_squares",
    operation="measurement.gauge.expected_mean_squares",
)
def multistage_expected_mean_squares(
    sizes: Sequence[int], variances: Sequence[float]
) -> list[float]:
    """Return the expected mean squares of a balanced nested layout.

    Stage ``l`` has ``a_l`` units inside each unit of stage ``l - 1`` (the
    last stage are the replicate readings) and the effect of stage ``l``
    has variance ``sigma_l^2``. With ``c_m = a_(m+1) ... a_s``,
    ``E(MS_l) = sum_(m >= l) c_m sigma_m^2`` (derived here).

    Args:
        sizes: ``a_1, ..., a_s``, each at least 2, ``s >= 2``.
        variances: ``sigma_1^2, ..., sigma_s^2``, non-negative.

    Returns:
        ``E(MS_1), ..., E(MS_s)``.

    Raises:
        ValueError: If the sizes or variances are invalid.

    Equation:
        [EQ-MEAS-MSA-063].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992] (not read for this record).

    """
    coef, _ = _stage_constants(sizes)
    if len(variances) != len(sizes):
        raise ValueError("one variance per stage is required")
    var = [require_finite_real(v, name="variance") for v in variances]
    if any(v < 0.0 for v in var):
        raise ValueError("variances must be non-negative")
    out = []
    for stage in range(len(sizes)):
        out.append(math.fsum(coef[m] * var[m] for m in range(stage, len(sizes))))
    return out


@_equation("EQ-MEAS-MSA-063")
def _walk(node: Any, depth: int, sizes: Sequence[int], flat: list[float]) -> None:
    """Check the shape of a nested array and append its readings.

    Args:
        node: The array or reading at this depth.
        depth: Depth of ``node``.
        sizes: Expected size at each depth.
        flat: List that receives the readings in storage order.

    Raises:
        ValueError: If the array is ragged or a reading is not finite.

    References:
        [EQ-MEAS-MSA-063]. No mathematical equation is evaluated.

    """
    if depth == len(sizes):
        if isinstance(node, (list, tuple)):
            raise ValueError("the nesting depth must be the same everywhere")
        flat.append(require_finite_real(node, name="reading"))
        return
    if not isinstance(node, (list, tuple)) or len(node) != sizes[depth]:
        raise ValueError("the study must be balanced")
    for child in node:
        _walk(child, depth + 1, sizes, flat)


@dataclass(frozen=True)
class MultiStageNestedStudy:
    """ANOVA of a balanced nested layout with any number of stages.

    Attributes:
        sizes: ``a_1, ..., a_s`` (the last is the number of replicates).
        names: Component names, one per stage.
        sums_of_squares: Sum of squares of each stage.
        degrees_of_freedom: ``nu_l = a_1 ... a_(l-1) (a_l - 1)``.
        mean_squares: ``MS_l``.
        coefficients: ``c_l = a_(l+1) ... a_s``.
        components: Unconstrained moment estimates ``(MS_l - MS_(l+1)) /
            c_l`` and ``MS_s`` for the last stage.
        negative_components: Names of negative estimates.
        satterthwaite_dof: Satterthwaite degrees of freedom of each
            component from the observed mean squares (``nan`` when the
            estimate is not positive).
        total: Sum of the components.

    References:
        [EQ-MEAS-MSA-063], [EQ-MEAS-MSA-064].

    """

    sizes: tuple[int, ...]
    names: tuple[str, ...]
    sums_of_squares: tuple[float, ...]
    degrees_of_freedom: tuple[int, ...]
    mean_squares: tuple[float, ...]
    coefficients: tuple[int, ...]
    components: tuple[float, ...]
    negative_components: tuple[str, ...]
    satterthwaite_dof: tuple[float, ...]
    total: float

    @_equation("EQ-MEAS-MSA-063")
    def expected_mean_squares(self, variances: Sequence[float]) -> list[float]:
        """Return ``E(MS_l)`` for the given stage variances.

        Args:
            variances: ``sigma_1^2, ..., sigma_s^2``.

        Returns:
            The expected mean squares.

        Equation:
            [EQ-MEAS-MSA-063].

        References:
            [EQ-MEAS-MSA-063].

        """
        return multistage_expected_mean_squares(self.sizes, variances)

    @_equation("EQ-MEAS-MSA-064")
    def component_variances(self, variances: Sequence[float]) -> list[float]:
        """Return the exact variance of each moment estimator.

        The mean squares are independent with
        ``Var(MS_l) = 2 E(MS_l)^2 / nu_l``, so the estimator
        ``(MS_l - MS_(l+1)) / c_l`` has variance
        ``2 (E_l^2 / nu_l + E_(l+1)^2 / nu_(l+1)) / c_l^2`` and the last
        stage ``2 E_s^2 / nu_s`` (derived here).

        Args:
            variances: ``sigma_1^2, ..., sigma_s^2``.

        Returns:
            The variance of each component estimator.

        Equation:
            [EQ-MEAS-MSA-064].

        References:
            [EQ-MEAS-MSA-064].

        """
        ems = self.expected_mean_squares(variances)
        out = []
        for stage in range(len(ems)):
            own = 2.0 * ems[stage] ** 2 / self.degrees_of_freedom[stage]
            if stage == len(ems) - 1:
                out.append(own)
            else:
                nxt = 2.0 * ems[stage + 1] ** 2 / self.degrees_of_freedom[stage + 1]
                out.append((own + nxt) / self.coefficients[stage] ** 2)
        return out

    @_equation("EQ-MEAS-MSA-064")
    def expected_dof(self, variances: Sequence[float]) -> list[float]:
        """Return the Satterthwaite degrees of freedom at the true variances.

        For the component ``theta_l = (E_l - E_(l+1)) / c_l`` it is
        ``2 theta_l^2 / Var(estimator)``, that is
        ``(E_l - E_(l+1))^2 / (E_l^2 / nu_l + E_(l+1)^2 / nu_(l+1))``, and
        ``nu_s`` for the last stage; ``nan`` when ``theta_l = 0``.

        Args:
            variances: ``sigma_1^2, ..., sigma_s^2``.

        Returns:
            The degrees of freedom of each component.

        Equation:
            [EQ-MEAS-MSA-064].

        References:
            [EQ-MEAS-MSA-064].

        """
        ems = self.expected_mean_squares(variances)
        out: list[float] = []
        for stage in range(len(ems)):
            if stage == len(ems) - 1:
                out.append(float(self.degrees_of_freedom[stage]))
                continue
            num = (ems[stage] - ems[stage + 1]) ** 2
            den = (
                ems[stage] ** 2 / self.degrees_of_freedom[stage]
                + ems[stage + 1] ** 2 / self.degrees_of_freedom[stage + 1]
            )
            out.append(num / den if num > 0.0 else math.nan)
        return out

    @_equation("EQ-MEAS-MSA-064")
    def component_intervals(self, level: float = 0.95) -> dict[str, ComponentInterval]:
        """Return the Satterthwaite interval of every component.

        Each component is ``(MS_l - MS_(l+1)) / c_l`` (a single mean square
        for the last stage) and is passed to
        :func:`uncertis.measurement.satterthwaite_interval`.

        Args:
            level: Coverage probability in ``(0, 1)``.

        Returns:
            The interval by component name.

        Equation:
            [EQ-MEAS-MSA-064].

        References:
            [EQ-MEAS-MSA-064].

        """
        out: dict[str, ComponentInterval] = {}
        last = len(self.names) - 1
        for stage, name in enumerate(self.names):
            if stage == last:
                out[name] = satterthwaite_interval(
                    [self.mean_squares[stage]],
                    [float(self.degrees_of_freedom[stage])],
                    [1.0],
                    level=level,
                    name=name,
                )
            else:
                c = float(self.coefficients[stage])
                out[name] = satterthwaite_interval(
                    [self.mean_squares[stage], self.mean_squares[stage + 1]],
                    [
                        float(self.degrees_of_freedom[stage]),
                        float(self.degrees_of_freedom[stage + 1]),
                    ],
                    [1.0 / c, -1.0 / c],
                    level=level,
                    name=name,
                )
        return out


@_equation("EQ-MEAS-MSA-063")
@_equation("EQ-MEAS-MSA-064")
@_source("REF-SEARLE-CASELLA-MCCULLOCH-1992", where=None, relation="background")
@_scientific_method(
    "uncertis.multistage_nested_study",
    operation="measurement.gauge.variance_component_anova",
)
def multistage_nested_study(
    y: Sequence[Any], *, names: Sequence[str] | None = None
) -> MultiStageNestedStudy:
    """Fit a balanced nested layout of any number of stages by ANOVA.

    ``y[i_1][i_2]...[i_s]`` has ``a_1`` units at the first stage, ``a_2``
    units of the second stage inside each, and so on to ``a_s`` replicate
    readings at the last stage. With ``m_l`` the mean of a stage-``l``
    unit, ``SS_l`` is the sum over stage-``l`` units of
    ``(number of readings in the unit) (m_l - m_(l-1))^2`` with ``m_(l-1)``
    the mean of the parent unit, ``MS_l = SS_l / nu_l`` with
    ``nu_l = a_1 ... a_(l-1) (a_l - 1)``. The moment estimators, derived
    here, are ``sigma_s^2 = MS_s`` and
    ``sigma_l^2 = (MS_l - MS_(l+1)) / c_l``, ``c_l = a_(l+1) ... a_s``,
    reported as computed even when negative. With three stages the
    estimates equal those of :func:`uncertis.measurement.nested_gauge_study`
    (operators, parts, replicates).

    Args:
        y: The nested array, at least two levels deep and balanced.
        names: One name per stage; the default is ``stage_1`` to
            ``stage_(s-1)`` and ``repeatability``.

    Returns:
        The ANOVA table, components and Satterthwaite degrees of freedom.

    Raises:
        ValueError: If the array is ragged, too small, not finite, or the
            number of names is wrong.

    Equation:
        [EQ-MEAS-MSA-063], [EQ-MEAS-MSA-064].

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992] (not read for this record).

    """
    sizes: list[int] = []
    node: Any = y
    while isinstance(node, (list, tuple)):
        if len(node) == 0:
            raise ValueError("a nested array must not be empty")
        sizes.append(len(node))
        node = node[0]
    coef, dof = _stage_constants(sizes)
    s = len(sizes)
    flat: list[float] = []
    _walk(y, 0, sizes, flat)
    labels = (
        tuple(names)
        if names is not None
        else (*(f"stage_{i + 1}" for i in range(s - 1)), "repeatability")
    )
    if len(labels) != s:
        raise ValueError("one name per stage is required")
    # level-l group means: contiguous blocks of coef[l] * ... readings
    means: list[list[float]] = [[math.fsum(flat) / len(flat)]]
    block = len(flat)
    for stage in range(s):
        block //= sizes[stage]
        count = len(flat) // block
        means.append(
            [math.fsum(flat[g * block : (g + 1) * block]) / block for g in range(count)]
        )
    ss = []
    block = len(flat)
    for stage in range(s):
        block //= sizes[stage]
        parent = means[stage]
        child = means[stage + 1]
        ss.append(
            math.fsum(
                block * (m - parent[g // sizes[stage]]) ** 2
                for g, m in enumerate(child)
            )
        )
    ms = [ss[i] / dof[i] for i in range(s)]
    comp = [(ms[i] - ms[i + 1]) / coef[i] for i in range(s - 1)] + [ms[s - 1]]
    sat: list[float] = []
    for i in range(s):
        if i == s - 1:
            sat.append(float(dof[i]))
            continue
        diff = ms[i] - ms[i + 1]
        den = ms[i] ** 2 / dof[i] + ms[i + 1] ** 2 / dof[i + 1]
        sat.append(diff * diff / den if diff > 0.0 and den > 0.0 else math.nan)
    return MultiStageNestedStudy(
        sizes=tuple(sizes),
        names=labels,
        sums_of_squares=tuple(ss),
        degrees_of_freedom=tuple(dof),
        mean_squares=tuple(ms),
        coefficients=tuple(coef),
        components=tuple(comp),
        negative_components=tuple(
            n for n, v in zip(labels, comp, strict=True) if v < 0.0
        ),
        satterthwaite_dof=tuple(sat),
        total=math.fsum(comp),
    )
