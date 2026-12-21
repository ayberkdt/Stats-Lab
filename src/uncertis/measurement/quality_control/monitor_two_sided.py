"""The two-sided tabular CUSUM: run lengths, a combination rule, an exact lattice.

Page's two-sided CUSUM runs an upper chart ``C+_t = max(0, C+_{t-1} + z_t - k)`` and a
lower chart ``C-_t = max(0, C-_{t-1} - z_t - k_l)`` side by side and signals when either
reaches its threshold ([EQ-MEAS-QC-011]).
:func:`uncertis.measurement.quality_control.monitors.cusum_arl` can already follow the
pair ``(C+, C-)`` jointly for the symmetric chart. This module adds, for independent
``N(delta, 1)`` readings:

* a joint Brook-Evans chain for charts whose two sides have their own
  allowance and threshold, or for either side alone, with the average run
  length and the probability of a signal within a horizon
  ([EQ-MEAS-QC-070], derived here as the same construction as
  [EQ-MEAS-QC-012] with a second statistic);
* the classical combination rule of the two one-sided average run lengths,
  ``1 / ARL = 1 / ARL_upper + 1 / ARL_lower`` ([EQ-MEAS-QC-071], labelled
  classical and not read; the two statistics are dependent, so it is checked
  rather than assumed: against the exact chain it was exact in most cases
  tried and off by up to a few percent when one threshold is small, see the
  tests);
* an exact chain for readings that live on an integer lattice, solved in
  rational arithmetic, which a path enumeration checks
  ([EQ-MEAS-QC-072], derived here).

The joint chain is an approximation that converges as the number of cells
grows; the lattice chain has no approximation. Nothing here covers
autocorrelated readings: the two-sided chart under AR(1) readings needs a
joint grid with the last reading and is in
:mod:`uncertis.measurement.quality_control.monitor_two_sided_ar1`.

Experimental (unreleased; ADR-0268).

References:
    [REF-PAGE-1954], [REF-BROOK-EVANS-1972]. Equations [EQ-MEAS-QC-070],
    [EQ-MEAS-QC-071], [EQ-MEAS-QC-072].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._scalar import normal_cdf as _phi
from uncertis.measurement.quality_control.monitors import (
    _cusum_cell,
    _interval_point,
    cusum_arl,
)
from uncertis.numerics.linalg.dense import lu_solve_probability_scale

__all__ = [
    "combine_one_sided_arls",
    "cusum_lattice_arl",
    "cusum_lattice_signal_probabilities",
    "cusum_signal_probabilities",
    "cusum_two_sided_arl",
    "cusum_two_sided_arl_combined",
]

_SIDES = ("both", "upper", "lower")


@_equation("EQ-MEAS-QC-070")
def _check_side(side: str) -> str:
    """Validate the side selector.

    Args:
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        The same string.

    Raises:
        ValueError: For any other value.

    References:
        [EQ-MEAS-QC-070]. No mathematical equation is evaluated.

    """
    if side not in _SIDES:
        raise ValueError("side must be 'both', 'upper' or 'lower'")
    return side


@_equation("EQ-MEAS-QC-070")
def _check_design(
    k: float,
    h: float,
    k_lower: float | None,
    h_lower: float | None,
) -> tuple[float, float, float, float]:
    """Validate the allowances and thresholds of the two sides.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        k_lower: Lower allowance, ``None`` for ``k``.
        h_lower: Lower threshold, ``None`` for ``h``.

    Returns:
        ``(k, h, k_lower, h_lower)`` as floats.

    Raises:
        ValueError: If a value is not finite or out of range.

    References:
        [EQ-MEAS-QC-070]. No mathematical equation is evaluated.

    """
    ku = require_finite_real(k, name="k")
    hu = require_finite_real(h, name="h")
    kl = ku if k_lower is None else require_finite_real(k_lower, name="k_lower")
    hl = hu if h_lower is None else require_finite_real(h_lower, name="h_lower")
    if ku < 0.0 or kl < 0.0 or hu <= 0.0 or hl <= 0.0:
        raise ValueError("need k >= 0 and h > 0 on both sides")
    return ku, hu, kl, hl


@_equation("EQ-MEAS-QC-070")
def _check_cells(n_states: int) -> int:
    """Validate the number of cells per statistic.

    Args:
        n_states: Cells per statistic.

    Returns:
        The same integer.

    Raises:
        ValueError: If it is not a positive integer.

    References:
        [EQ-MEAS-QC-070]. No mathematical equation is evaluated.

    """
    if isinstance(n_states, bool) or not isinstance(n_states, int) or n_states < 1:
        raise ValueError("n_states must be a positive integer")
    return n_states


@_equation("EQ-MEAS-QC-070")
def _joint_rows(
    design: tuple[float, float, float, float],
    delta: float,
    n: int,
    side: str,
) -> list[list[tuple[int, float]]]:
    """Return the sparse transition rows of the joint chain.

    Each statistic is cut into ``n`` cells of width ``w = 2 h / (2 n - 1)``
    (cell 0 is ``[0, w/2)``, cell ``j`` is ``[(j - 1/2) w, (j + 1/2) w)``)
    and a cell is represented by ``j w``. Every cell edge of both statistics
    is a cut of the reading ``y = z - delta`` (standard normal), so each
    interval between cuts maps to one pair of cells, or to the signal.

    Args:
        design: ``(k, h, k_lower, h_lower)``.
        delta: Mean of the readings.
        n: Cells per active statistic.
        side: ``"both"``, ``"upper"`` or ``"lower"``; an inactive side keeps
            one cell and cannot signal.

    Returns:
        For each state ``i * n_l + j`` the nonzero ``(column, probability)``
        pairs; missing mass is the probability of a signal.

    References:
        [EQ-MEAS-QC-070]. Evaluates the interval probabilities
        ``Phi(hi) - Phi(lo)`` of the cut readings.

    """
    ku, hu, kl, hl = design
    on_u = side in ("both", "upper")
    on_l = side in ("both", "lower")
    nu = n if on_u else 1
    nl = n if on_l else 1
    wu = 2.0 * hu / (2 * n - 1)
    wl = 2.0 * hl / (2 * n - 1)
    edges_u = [(c - 0.5) * wu for c in range(1, n + 1)] if on_u else []
    edges_l = [(c - 0.5) * wl for c in range(1, n + 1)] if on_l else []
    rows: list[list[tuple[int, float]]] = []
    for i in range(nu):
        a = i * wu
        for j in range(nl):
            b = j * wl
            cuts = [e - a - delta + ku for e in edges_u]
            cuts += [b - delta - kl - e for e in edges_l]
            bounds = [-math.inf, *sorted(cuts), math.inf]
            acc: dict[int, float] = {}
            for lo, hi in pairwise(bounds):
                if hi - lo <= 0.0:
                    continue
                y = _interval_point(lo, hi)
                up = a + delta + y - ku
                down = b - delta - y - kl
                if (on_u and up >= hu) or (on_l and down >= hl):
                    continue
                ci = _cusum_cell(up, wu, nu) if on_u else 0
                cj = _cusum_cell(down, wl, nl) if on_l else 0
                col = ci * nl + cj
                acc[col] = acc.get(col, 0.0) + _phi(hi) - _phi(lo)
            rows.append(sorted(acc.items()))
    return rows


@_equation("EQ-MEAS-QC-070")
@_source("REF-BROOK-EVANS-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.cusum_two_sided_arl",
    operation="measurement.quality_control.average_run_length",
)
def cusum_two_sided_arl(
    k: float,
    h: float,
    *,
    shift: float = 0.0,
    k_lower: float | None = None,
    h_lower: float | None = None,
    side: str = "both",
    n_states: int = 12,
) -> float:
    """Average run length of the two-sided CUSUM by a joint Brook-Evans chain.

    The pair ``(C+, C-)`` is followed jointly, each statistic discretized as
    in :func:`uncertis.measurement.quality_control.monitors.cusum_arl`, with its own
    allowance and threshold. The cost grows as ``n_states ** 6``.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        shift: Mean ``delta`` of the independent unit-variance standardized
            readings; a positive shift moves the upper statistic towards its
            threshold and the lower one away.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"`` (default), or ``"upper"`` / ``"lower"`` for the
            one-sided chart in which the other side cannot signal.
        n_states: Cells per active statistic.

    Returns:
        The run length from zero statistics.

    Raises:
        ValueError: If a parameter is out of range or the system is singular.

    References:
        [EQ-MEAS-QC-070], [REF-BROOK-EVANS-1972].

    """
    design = _check_design(k, h, k_lower, h_lower)
    delta = require_finite_real(shift, name="shift")
    n = _check_cells(n_states)
    rows = _joint_rows(design, delta, n, _check_side(side))
    size = len(rows)
    system = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    for i, row in enumerate(rows):
        for col, prob in row:
            system[i][col] -= prob
    return float(
        lu_solve_probability_scale(tuple(map(tuple, system)), (1.0,) * size)[0]
    )


@_equation("EQ-MEAS-QC-070")
@_scientific_method(
    "uncertis.cusum_signal_probabilities",
    operation="measurement.quality_control.signal_probabilities",
)
def cusum_signal_probabilities(
    k: float,
    h: float,
    horizon: int,
    *,
    shift: float = 0.0,
    k_lower: float | None = None,
    h_lower: float | None = None,
    side: str = "both",
    n_states: int = 12,
) -> list[float]:
    """Probability that the CUSUM has signalled by each reading up to a horizon.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        horizon: Number of readings ``T >= 1``.
        shift: Mean of the independent unit-variance readings.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.
        n_states: Cells per active statistic.

    Returns:
        ``[P(RL <= t) for t = 1, ..., horizon]`` from zero statistics.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-070].

    """
    design = _check_design(k, h, k_lower, h_lower)
    delta = require_finite_real(shift, name="shift")
    n = _check_cells(n_states)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    rows = _joint_rows(design, delta, n, _check_side(side))
    return _propagate(rows, horizon)


@_equation("EQ-MEAS-QC-070")
def _propagate(
    rows: Sequence[Sequence[tuple[int, float]]], horizon: int
) -> list[float]:
    """Return ``P(RL <= t)`` by propagating the state law through sparse rows.

    Args:
        rows: Sparse substochastic rows; the missing mass is a signal.
        horizon: Number of steps.

    Returns:
        ``[P(RL <= t) for t = 1, ..., horizon]`` from state 0.

    References:
        [EQ-MEAS-QC-070]. Evaluates ``P(RL > t) = e_0 P^t 1``.

    """
    law = [0.0] * len(rows)
    law[0] = 1.0
    out: list[float] = []
    for _ in range(horizon):
        nxt = [0.0] * len(rows)
        for i, mass in enumerate(law):
            if mass == 0.0:
                continue
            for col, prob in rows[i]:
                nxt[col] += mass * prob
        law = nxt
        out.append(1.0 - math.fsum(law))
    return out


@_equation("EQ-MEAS-QC-071")
@_scientific_method(
    "uncertis.combine_one_sided_arls",
    operation="measurement.quality_control.two_sided_run_length_from_one_sided",
)
def combine_one_sided_arls(arl_upper: float, arl_lower: float) -> float:
    """Combine two one-sided average run lengths into a two-sided one.

    The classical rule treats the signal times of the two one-sided charts
    as independent geometric-like waiting times, so the signal rates add:
    ``1 / ARL = 1 / ARL_upper + 1 / ARL_lower``. The rule is classical and
    was not read for this entry. The two statistics are dependent, so it is
    not an identity: against the exact chains it was exact in most cases
    tried (equal fractions on a lattice, equal to rounding on the cell chain)
    and off by up to 6.7 percent when one threshold is small, see the tests.

    Args:
        arl_upper: One-sided run length of the upper chart, positive; an
            infinite value means that the side cannot signal.
        arl_lower: One-sided run length of the lower chart, likewise.

    Returns:
        The combined run length; one side alone if the other is infinite,
        and infinity if both are.

    Raises:
        ValueError: If a run length is not positive or is NaN.

    References:
        [EQ-MEAS-QC-071].

    """
    values = []
    for name, value in (("arl_upper", arl_upper), ("arl_lower", arl_lower)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a real number")
        if math.isnan(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive")
        values.append(float(value))
    rate = sum(0.0 if math.isinf(v) else 1.0 / v for v in values)
    return math.inf if rate == 0.0 else 1.0 / rate


@_equation("EQ-MEAS-QC-012")
@_equation("EQ-MEAS-QC-071")
@_scientific_method(
    "uncertis.cusum_two_sided_arl_combined",
    operation="measurement.quality_control.average_run_length",
)
def cusum_two_sided_arl_combined(
    k: float,
    h: float,
    *,
    shift: float = 0.0,
    k_lower: float | None = None,
    h_lower: float | None = None,
    n_states: int = 100,
) -> float:
    """Two-sided run length from the two one-sided chains and the rule.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        shift: Mean of the independent unit-variance readings.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        n_states: Cells of each one-sided chain.

    Returns:
        ``combine_one_sided_arls`` of the upper chart at ``shift`` and the
        lower chart, which is the upper chart of the negated readings and so
        runs at ``-shift``.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-071], [EQ-MEAS-QC-012].

    """
    ku, hu, kl, hl = _check_design(k, h, k_lower, h_lower)
    delta = require_finite_real(shift, name="shift")
    upper = cusum_arl(ku, hu, shift=delta, n_states=n_states)
    lower = cusum_arl(kl, hl, shift=-delta, n_states=n_states)
    return combine_one_sided_arls(upper, lower)


@_equation("EQ-MEAS-QC-072")
def _lattice_steps(
    steps: Sequence[tuple[int, float | Fraction]],
) -> list[tuple[int, Fraction]]:
    """Validate a lattice step law and return it with exact probabilities.

    Args:
        steps: Pairs ``(value, probability)`` with integer values.

    Returns:
        The pairs with ``Fraction`` probabilities.

    Raises:
        ValueError: If a value is not an integer, a probability is negative
            or the probabilities do not sum to one (to 1e-12 for floats).

    References:
        [EQ-MEAS-QC-072]. No mathematical equation is evaluated.

    """
    out: list[tuple[int, Fraction]] = []
    for value, prob in steps:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("lattice values must be integers")
        p = Fraction(prob)
        if p < 0:
            raise ValueError("lattice probabilities must be nonnegative")
        out.append((value, p))
    if not out:
        raise ValueError("steps must not be empty")
    total = sum((p for _, p in out), Fraction(0))
    if abs(Fraction(total) - 1) > Fraction(1, 10**12):
        raise ValueError("lattice probabilities must sum to one")
    return out


@_equation("EQ-MEAS-QC-072")
def _lattice_design(
    k: int, h: int, k_lower: int | None, h_lower: int | None
) -> tuple[int, int, int, int]:
    """Validate the integer allowances and thresholds of the lattice chart.

    Args:
        k: Upper allowance, a nonnegative integer.
        h: Upper threshold, a positive integer.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.

    Returns:
        ``(k, h, k_lower, h_lower)``.

    Raises:
        ValueError: If a value is not an integer in range.

    References:
        [EQ-MEAS-QC-072]. No mathematical equation is evaluated.

    """
    kl = k if k_lower is None else k_lower
    hl = h if h_lower is None else h_lower
    for name, v in (("k", k), ("h", h), ("k_lower", kl), ("h_lower", hl)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{name} must be an integer on the lattice")
    if k < 0 or kl < 0 or h < 1 or hl < 1:
        raise ValueError("need k >= 0 and h >= 1 on both sides")
    return k, h, kl, hl


@_equation("EQ-MEAS-QC-072")
def _lattice_rows(
    steps: list[tuple[int, Fraction]],
    design: tuple[int, int, int, int],
    side: str,
) -> list[dict[int, Fraction]]:
    """Return the exact transition rows of the lattice chain.

    The states are the pairs ``(u, l)`` of the two statistics, ``0 <= u < h``
    and ``0 <= l < h_lower`` (an inactive side keeps the value zero), and the
    state index is ``u * n_l + l``.

    Args:
        steps: Validated step law.
        design: ``(k, h, k_lower, h_lower)``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        For each state the map from next state to probability; the missing
        mass is a signal.

    References:
        [EQ-MEAS-QC-072]. Evaluates ``u' = max(0, u + z - k)`` and
        ``l' = max(0, l - z - k_lower)``.

    """
    ku, hu, kl, hl = design
    on_u = side in ("both", "upper")
    on_l = side in ("both", "lower")
    nu = hu if on_u else 1
    nl = hl if on_l else 1
    rows: list[dict[int, Fraction]] = []
    for u in range(nu):
        for low in range(nl):
            acc: dict[int, Fraction] = {}
            for z, p in steps:
                u2 = max(0, u + z - ku) if on_u else 0
                l2 = max(0, low - z - kl) if on_l else 0
                if (on_u and u2 >= hu) or (on_l and l2 >= hl):
                    continue
                col = u2 * nl + l2
                acc[col] = acc.get(col, Fraction(0)) + p
            rows.append(acc)
    return rows


@_equation("EQ-MEAS-QC-072")
@_scientific_method(
    "uncertis.cusum_lattice_arl",
    operation="measurement.quality_control.average_run_length",
)
def cusum_lattice_arl(
    steps: Sequence[tuple[int, float | Fraction]],
    k: int,
    h: int,
    *,
    k_lower: int | None = None,
    h_lower: int | None = None,
    side: str = "both",
) -> Fraction:
    """Exact average run length of a CUSUM whose readings live on a lattice.

    The statistics move on the integers, so the pair ``(C+, C-)`` is an
    exactly finite Markov chain and ``(I - P) L = 1`` is solved in rational
    arithmetic by Gaussian elimination.

    Args:
        steps: The law of a reading as pairs ``(integer value,
            probability)``.
        k: Upper allowance, a nonnegative integer.
        h: Upper threshold, a positive integer.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        The run length from zero statistics as an exact ``Fraction``.

    Raises:
        ValueError: If an input is out of range or a signal is not certain
            (a singular system).

    References:
        [EQ-MEAS-QC-072].

    """
    law = _lattice_steps(steps)
    design = _lattice_design(k, h, k_lower, h_lower)
    rows = _lattice_rows(law, design, _check_side(side))
    size = len(rows)
    aug = [[Fraction(0)] * (size + 1) for _ in range(size)]
    for i, row in enumerate(rows):
        aug[i][i] += 1
        aug[i][size] = Fraction(1)
        for col, prob in row.items():
            aug[i][col] -= prob
    for c in range(size):
        pivot = next((r for r in range(c, size) if aug[r][c] != 0), None)
        if pivot is None:
            raise ValueError("the chart can never signal for this step law")
        aug[c], aug[pivot] = aug[pivot], aug[c]
        inv = 1 / aug[c][c]
        aug[c] = [v * inv for v in aug[c]]
        for r in range(size):
            if r != c and aug[r][c] != 0:
                f = aug[r][c]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[c], strict=True)]
    return aug[0][size]


@_equation("EQ-MEAS-QC-072")
@_scientific_method(
    "uncertis.cusum_lattice_signal_probabilities",
    operation="measurement.quality_control.signal_probabilities",
)
def cusum_lattice_signal_probabilities(
    steps: Sequence[tuple[int, float | Fraction]],
    k: int,
    h: int,
    horizon: int,
    *,
    k_lower: int | None = None,
    h_lower: int | None = None,
    side: str = "both",
) -> list[Fraction]:
    """Exact probability of a signal by each reading of a lattice CUSUM.

    Args:
        steps: The law of a reading as pairs ``(integer value,
            probability)``.
        k: Upper allowance, a nonnegative integer.
        h: Upper threshold, a positive integer.
        horizon: Number of readings, at least one.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        ``[P(RL <= t) for t = 1, ..., horizon]`` as exact fractions.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-072].

    """
    law = _lattice_steps(steps)
    design = _lattice_design(k, h, k_lower, h_lower)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    rows = _lattice_rows(law, design, _check_side(side))
    dist = [Fraction(0)] * len(rows)
    dist[0] = Fraction(1)
    out: list[Fraction] = []
    for _ in range(horizon):
        nxt = [Fraction(0)] * len(rows)
        for i, mass in enumerate(dist):
            if mass == 0:
                continue
            for col, prob in rows[i].items():
                nxt[col] += mass * prob
        dist = nxt
        out.append(Fraction(1) - sum(dist, Fraction(0)))
    return out
