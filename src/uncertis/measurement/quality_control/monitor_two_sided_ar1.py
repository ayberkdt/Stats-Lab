"""The two-sided CUSUM under autocorrelated readings: run lengths and limits.

:mod:`uncertis.measurement.quality_control.monitor_two_sided` treats independent
readings and :mod:`uncertis.measurement.quality_control.monitor_delay_ar1` the upper
chart under AR(1) readings, and both stop short of the two-sided chart under dependence:
the pair of statistics ``(C+, C-)`` is not Markov alone, and together with the last
reading it lives on a three-dimensional state. This module adds four things.

* An exact chain when the readings are a finite-state Markov chain on the
  integers ([EQ-MEAS-QC-080], derived here). The state ``(C+, C-, z)`` is then
  finite, so the run length and the probability of a signal within a horizon
  are exact rational numbers. The lattice analogue of an AR(1) process is the
  chain that repeats the last reading with probability ``phi`` and draws a
  fresh one from a fixed law otherwise; it is a stationary chain with
  correlation ``phi ** t`` at lag ``t`` (the construction is classical and was
  not read, the correlation is checked in the tests).
* A joint grid for stationary Gaussian AR(1) readings ([EQ-MEAS-QC-081],
  derived here): the cells of ``C+`` and ``C-`` of
  :func:`uncertis.measurement.quality_control.monitor_two_sided.cusum_two_sided_arl`
  times equal-width cells of the last reading. Every cell edge of the three coordinates
  is a cut of the next reading, so each interval between cuts maps to one successor cell
  and its probability is a difference of normal distribution functions. At ``phi = 0``
  the reading memory drops out and the run length equals that of the independent chain
  to rounding; for ``phi != 0`` the chain is an approximation that converges with the
  number of cells and is checked against the one-sided Nystroem solution and against
  seeded runs.
* The chart of one-step prediction errors for a known coefficient
  ([EQ-MEAS-QC-082], derived here): its readings are independent, the first
  one shifted by ``delta`` and later ones by ``delta (1 - phi) / sqrt(1 -
  phi^2)``, so the run length is an exact two-stage independent chain.
* A seeded run-length simulation of the chart on readings or on residuals with
  a possibly misspecified coefficient, and the threshold that gives a target
  run length ([EQ-MEAS-QC-083], derived here), found by a bracketed root
  search on the grid chain and by an integer search on the lattice chain.

The cost of the grid chain grows as ``(n_states ** 2 * n_z) ** 3``; keep the
grids small.

Experimental (unreleased; ADR-0289).

References:
    [REF-PAGE-1954], [REF-BROOK-EVANS-1972]. Equations [EQ-MEAS-QC-080],
    [EQ-MEAS-QC-081], [EQ-MEAS-QC-082], [EQ-MEAS-QC-083].

"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._scalar import normal_cdf as _phi
from uncertis.core.random_streams import derive_seed
from uncertis.measurement.quality_control.monitor_steady_ar1 import _bracket, _illinois
from uncertis.measurement.quality_control.monitor_two_sided import (
    _check_cells,
    _check_design,
    _check_side,
    _joint_rows,
    _lattice_design,
    _lattice_steps,
)
from uncertis.measurement.quality_control.monitors import _cusum_cell, _interval_point
from uncertis.numerics.linalg.dense import lu_solve_probability_scale

__all__ = [
    "RunLengthStudy",
    "cusum_lattice_dar1_arl",
    "cusum_lattice_dar1_limit",
    "cusum_lattice_dar1_signal_probabilities",
    "cusum_markov_lattice_arl",
    "cusum_markov_lattice_signal_probabilities",
    "cusum_two_sided_arl_ar1",
    "cusum_two_sided_limit_ar1",
    "cusum_two_sided_residual_arl",
    "cusum_two_sided_run_length_study",
    "cusum_two_sided_signal_probabilities_ar1",
    "dar1_chain",
]

_SQRT_2PI = math.sqrt(2.0 * math.pi)


@_equation("EQ-MEAS-QC-081")
def _check_phi(phi: float) -> float:
    """Validate the AR(1) coefficient.

    Args:
        phi: Coefficient.

    Returns:
        The finite coefficient in ``(-1, 1)``.

    Raises:
        ValueError: If it is outside ``(-1, 1)``.

    References:
        [EQ-MEAS-QC-081]. No mathematical equation is evaluated.

    """
    value = require_finite_real(phi, name="phi")
    if not -1.0 < value < 1.0:
        raise ValueError("phi must lie strictly between -1 and 1")
    return value


@_equation("EQ-MEAS-QC-080")
def _check_horizon(horizon: int) -> int:
    """Validate a horizon.

    Args:
        horizon: Number of readings.

    Returns:
        The same integer.

    Raises:
        ValueError: If it is not a positive integer.

    References:
        [EQ-MEAS-QC-080]. No mathematical equation is evaluated.

    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    return horizon


@_equation("EQ-MEAS-QC-083")
def _check_target(target_arl: float) -> float:
    """Validate a target run length.

    Args:
        target_arl: Target.

    Returns:
        The finite value above one.

    Raises:
        ValueError: If it is not above one.

    References:
        [EQ-MEAS-QC-083]. No mathematical equation is evaluated.

    """
    value = require_finite_real(target_arl, name="target_arl")
    if value <= 1.0:
        raise ValueError("target_arl must exceed 1")
    return value


@_equation("EQ-MEAS-QC-080")
@_scientific_method(
    "uncertis.dar1_chain", operation="measurement.quality_control.lattice_ar1_chain"
)
def dar1_chain(
    steps: Sequence[tuple[int, float | Fraction]], phi: float | Fraction
) -> tuple[list[int], list[Fraction], list[list[Fraction]]]:
    """Return the lattice AR(1) chain: repeat with probability ``phi``.

    The next reading equals the last one with probability ``phi`` and is a
    fresh draw from the law ``pi`` otherwise, so
    ``P(b | a) = phi 1{a = b} + (1 - phi) pi(b)``. The chain is stationary
    with marginal ``pi``, and the correlation of two readings ``t`` apart is
    ``phi ** t``.

    Args:
        steps: The marginal law as pairs ``(integer value, probability)``.
        phi: Repeat probability in ``[0, 1)``; a float is taken exactly.

    Returns:
        ``(values, initial, transition)`` with the values in the order given,
        the initial law ``pi`` and the exact transition matrix.

    Raises:
        ValueError: If the law or ``phi`` is out of range.

    References:
        [EQ-MEAS-QC-080].

    """
    law = _lattice_steps(steps)
    if isinstance(phi, bool) or not isinstance(phi, (int, float, Fraction)):
        raise ValueError("phi must be a real number")
    p = Fraction(phi)
    if not 0 <= p < 1:
        raise ValueError("phi must lie in [0, 1) for the lattice chain")
    values = [v for v, _ in law]
    if len(set(values)) != len(values):
        raise ValueError("lattice values must be distinct")
    pi = [q for _, q in law]
    n = len(values)
    matrix = [
        [(p if a == b else Fraction(0)) + (1 - p) * pi[b] for b in range(n)]
        for a in range(n)
    ]
    return values, pi, matrix


@_equation("EQ-MEAS-QC-080")
def _check_markov(
    values: Sequence[int],
    initial: Sequence[float | Fraction],
    transition: Sequence[Sequence[float | Fraction]],
) -> tuple[list[int], list[Fraction], list[list[Fraction]]]:
    """Validate a finite Markov chain of integer readings.

    Args:
        values: Distinct integer reading of each state.
        initial: Law of the first reading over the states.
        transition: Row-stochastic matrix over the states.

    Returns:
        The same objects with ``Fraction`` probabilities.

    Raises:
        ValueError: If a value is not an integer or repeats, a probability is
            negative, or a law does not sum to one (to 1e-12 for floats).

    References:
        [EQ-MEAS-QC-080]. No mathematical equation is evaluated.

    """
    vals = list(values)
    n = len(vals)
    if n == 0:
        raise ValueError("the chain needs at least one state")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in vals):
        raise ValueError("lattice values must be integers")
    if len(set(vals)) != n:
        raise ValueError("lattice values must be distinct")
    if len(initial) != n or len(transition) != n:
        raise ValueError("initial law and transition matrix must match the values")
    tol = Fraction(1, 10**12)
    init = [Fraction(p) for p in initial]
    rows = [[Fraction(p) for p in row] for row in transition]
    for row in [init, *rows]:
        if len(row) != n or any(p < 0 for p in row):
            raise ValueError("probabilities must be nonnegative and match the values")
        if abs(sum(row, Fraction(0)) - 1) > tol:
            raise ValueError("every law must sum to one")
    return vals, init, rows


@_equation("EQ-MEAS-QC-080")
def _markov_rows(
    chain: tuple[list[int], list[Fraction], list[list[Fraction]]],
    design: tuple[int, int, int, int],
    side: str,
) -> tuple[list[dict[int, Fraction]], dict[int, Fraction]]:
    """Return the transition rows and the first-reading law of the lattice chain.

    The state is ``(u, l, a)`` with the statistics ``0 <= u < h``,
    ``0 <= l < h_lower`` (an inactive side keeps zero) and the last reading
    ``a``; its index is ``(u * n_l + l) * R + a``.

    Args:
        chain: Validated ``(values, initial, transition)``.
        design: ``(k, h, k_lower, h_lower)``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        The map from next state to probability for every state, and the map
        for the first reading; missing mass is a signal.

    References:
        [EQ-MEAS-QC-080]. Evaluates ``u' = max(0, u + z - k)`` and
        ``l' = max(0, l - z - k_lower)`` with ``z`` the new reading.

    """
    values, initial, transition = chain
    ku, hu, kl, hl = design
    on_u = side in ("both", "upper")
    on_l = side in ("both", "lower")
    nu = hu if on_u else 1
    nl = hl if on_l else 1
    big_r = len(values)

    def move(u: int, low: int, b: int) -> int | None:
        """Return the successor state after reading ``b``, or ``None``.

        Args:
            u: Upper statistic.
            low: Lower statistic.
            b: Index of the new reading.

        Returns:
            The state index, ``None`` for a signal.

        References:
            [EQ-MEAS-QC-080]. Evaluates the two reflected recursions.

        """
        z = values[b]
        u2 = max(0, u + z - ku) if on_u else 0
        l2 = max(0, low - z - kl) if on_l else 0
        if (on_u and u2 >= hu) or (on_l and l2 >= hl):
            return None
        return (u2 * nl + l2) * big_r + b

    rows: list[dict[int, Fraction]] = []
    for u in range(nu):
        for low in range(nl):
            for a in range(big_r):
                acc: dict[int, Fraction] = {}
                for b in range(big_r):
                    col = move(u, low, b)
                    if col is not None and transition[a][b] != 0:
                        acc[col] = acc.get(col, Fraction(0)) + transition[a][b]
                rows.append(acc)
    start: dict[int, Fraction] = {}
    for b in range(big_r):
        col = move(0, 0, b)
        if col is not None and initial[b] != 0:
            start[col] = start.get(col, Fraction(0)) + initial[b]
    return rows, start


@_equation("EQ-MEAS-QC-080")
def _solve_exact(rows: list[dict[int, Fraction]]) -> list[Fraction]:
    """Solve ``(I - P) L = 1`` in rational arithmetic.

    Args:
        rows: Sparse substochastic rows.

    Returns:
        ``L``, the mean number of further readings from every state.

    Raises:
        ValueError: If a signal is not certain (a singular system).

    References:
        [EQ-MEAS-QC-080]. Evaluates ``L = (I - P)^{-1} 1`` by Gauss-Jordan
        elimination.

    """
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
            raise ValueError("the chart can never signal for this reading chain")
        aug[c], aug[pivot] = aug[pivot], aug[c]
        inv = 1 / aug[c][c]
        aug[c] = [v * inv for v in aug[c]]
        for r in range(size):
            if r != c and aug[r][c] != 0:
                f = aug[r][c]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[c], strict=True)]
    return [aug[i][size] for i in range(size)]


@_equation("EQ-MEAS-QC-080")
@_scientific_method(
    "uncertis.cusum_markov_lattice_arl",
    operation="measurement.quality_control.two_sided_cusum_average_run_length",
)
def cusum_markov_lattice_arl(
    values: Sequence[int],
    initial: Sequence[float | Fraction],
    transition: Sequence[Sequence[float | Fraction]],
    k: int,
    h: int,
    *,
    k_lower: int | None = None,
    h_lower: int | None = None,
    side: str = "both",
) -> Fraction:
    """Exact run length of a two-sided CUSUM on Markov-dependent integer readings.

    The readings are a finite Markov chain with the given first-reading law
    and transition matrix, so ``(C+, C-, last reading)`` is a finite chain and
    ``(I - P) L = 1`` is solved in rational arithmetic.

    Args:
        values: Distinct integer reading of each state.
        initial: Law of the first reading.
        transition: Row-stochastic matrix of the readings.
        k: Upper allowance, a nonnegative integer.
        h: Upper threshold, a positive integer.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        The run length from zero statistics as an exact ``Fraction``.

    Raises:
        ValueError: If an input is out of range or a signal is not certain.

    References:
        [EQ-MEAS-QC-080].

    """
    chain = _check_markov(values, initial, transition)
    design = _lattice_design(k, h, k_lower, h_lower)
    rows, start = _markov_rows(chain, design, _check_side(side))
    remaining = _solve_exact(rows)
    return 1 + sum((p * remaining[c] for c, p in start.items()), Fraction(0))


@_equation("EQ-MEAS-QC-080")
@_scientific_method(
    "uncertis.cusum_markov_lattice_signal_probabilities",
    operation="measurement.quality_control.two_sided_cusum_signal_probability",
)
def cusum_markov_lattice_signal_probabilities(
    values: Sequence[int],
    initial: Sequence[float | Fraction],
    transition: Sequence[Sequence[float | Fraction]],
    k: int,
    h: int,
    horizon: int,
    *,
    k_lower: int | None = None,
    h_lower: int | None = None,
    side: str = "both",
) -> list[Fraction]:
    """Exact probability of a signal by each reading of a Markov lattice CUSUM.

    Args:
        values: Distinct integer reading of each state.
        initial: Law of the first reading.
        transition: Row-stochastic matrix of the readings.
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
        [EQ-MEAS-QC-080].

    """
    chain = _check_markov(values, initial, transition)
    design = _lattice_design(k, h, k_lower, h_lower)
    _check_horizon(horizon)
    rows, start = _markov_rows(chain, design, _check_side(side))
    dist = [Fraction(0)] * len(rows)
    for col, prob in start.items():
        dist[col] += prob
    out = [Fraction(1) - sum(dist, Fraction(0))]
    for _ in range(horizon - 1):
        nxt = [Fraction(0)] * len(rows)
        for i, mass in enumerate(dist):
            if mass == 0:
                continue
            for col, prob in rows[i].items():
                nxt[col] += mass * prob
        dist = nxt
        out.append(Fraction(1) - sum(dist, Fraction(0)))
    return out


@_equation("EQ-MEAS-QC-080")
@_scientific_method(
    "uncertis.cusum_lattice_dar1_arl",
    operation="measurement.quality_control.average_run_length",
)
def cusum_lattice_dar1_arl(
    steps: Sequence[tuple[int, float | Fraction]],
    phi: float | Fraction,
    k: int,
    h: int,
    *,
    k_lower: int | None = None,
    h_lower: int | None = None,
    side: str = "both",
) -> Fraction:
    """Exact run length of a two-sided CUSUM on lattice AR(1) readings.

    Args:
        steps: Marginal law as pairs ``(integer value, probability)``.
        phi: Repeat probability in ``[0, 1)`` (the lag-one correlation).
        k: Upper allowance, a nonnegative integer.
        h: Upper threshold, a positive integer.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        The exact run length; at ``phi = 0`` it equals
        :func:`uncertis.measurement.quality_control.monitor_two_sided.cusum_lattice_arl`.

    Raises:
        ValueError: If an input is out of range or a signal is not certain.

    References:
        [EQ-MEAS-QC-080].

    """
    values, initial, matrix = dar1_chain(steps, phi)
    return cusum_markov_lattice_arl(
        values, initial, matrix, k, h, k_lower=k_lower, h_lower=h_lower, side=side
    )


@_equation("EQ-MEAS-QC-080")
@_scientific_method(
    "uncertis.cusum_lattice_dar1_signal_probabilities",
    operation="measurement.quality_control.signal_probabilities",
)
def cusum_lattice_dar1_signal_probabilities(
    steps: Sequence[tuple[int, float | Fraction]],
    phi: float | Fraction,
    k: int,
    h: int,
    horizon: int,
    *,
    k_lower: int | None = None,
    h_lower: int | None = None,
    side: str = "both",
) -> list[Fraction]:
    """Exact probability of a signal by each reading, lattice AR(1) readings.

    Args:
        steps: Marginal law as pairs ``(integer value, probability)``.
        phi: Repeat probability in ``[0, 1)``.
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
        [EQ-MEAS-QC-080].

    """
    values, initial, matrix = dar1_chain(steps, phi)
    return cusum_markov_lattice_signal_probabilities(
        values,
        initial,
        matrix,
        k,
        h,
        horizon,
        k_lower=k_lower,
        h_lower=h_lower,
        side=side,
    )


@_equation("EQ-MEAS-QC-083")
@_scientific_method(
    "uncertis.cusum_lattice_dar1_limit",
    operation="measurement.quality_control.control_limit_design",
)
def cusum_lattice_dar1_limit(
    steps: Sequence[tuple[int, float | Fraction]],
    phi: float | Fraction,
    k: int,
    target_arl: float | Fraction,
    *,
    side: str = "both",
    h_max: int = 64,
) -> tuple[int, Fraction]:
    """Smallest integer threshold whose exact run length reaches a target.

    The run length does not decrease when a threshold grows (a path that
    signals at a larger threshold signals at a smaller one), so a bracket and
    a bisection on the integers find the smallest threshold.

    Args:
        steps: Marginal law as pairs ``(integer value, probability)``.
        phi: Repeat probability in ``[0, 1)``.
        k: Allowance of both sides, a nonnegative integer.
        target_arl: Run length to reach.
        side: ``"both"``, ``"upper"`` or ``"lower"``.
        h_max: Largest threshold considered.

    Returns:
        ``(h, arl)`` with ``arl >= target_arl`` and the run length at
        ``h - 1`` below it.

    Raises:
        ValueError: If even ``h_max`` falls short or an input is out of range.

    References:
        [EQ-MEAS-QC-083].

    """
    target = Fraction(target_arl)
    if target <= 1:
        raise ValueError("target_arl must exceed 1")
    if isinstance(h_max, bool) or not isinstance(h_max, int) or h_max < 1:
        raise ValueError("h_max must be a positive integer")

    def arl(h: int) -> Fraction:
        """Return the exact run length at threshold ``h``.

        Args:
            h: Threshold of both sides.

        Returns:
            The run length.

        References:
            [EQ-MEAS-QC-080].

        """
        return cusum_lattice_dar1_arl(steps, phi, k, h, side=side)

    if arl(h_max) < target:
        raise ValueError("the target run length is not reached by h_max")
    low, high = 0, h_max
    while high - low > 1:
        mid = (low + high) // 2
        if arl(mid) >= target:
            high = mid
        else:
            low = mid
    return high, arl(high)


@dataclass(frozen=True)
class _GridChain:
    """Sparse rows and first-reading law of the Gaussian AR(1) grid chain.

    Attributes:
        rows: For each state the nonzero ``(column, probability)`` pairs.
        start: The same pairs for the first reading.

    References:
        [EQ-MEAS-QC-081]. No mathematical equation is evaluated.

    """

    rows: list[list[tuple[int, float]]]
    start: list[tuple[int, float]]


@_equation("EQ-MEAS-QC-081")
def _cell_moments(edges: Sequence[float]) -> list[tuple[float, float]]:
    """Return the conditional means and variances of the standard normal.

    Args:
        edges: Ascending interior edges; the outer cells are unbounded.

    Returns:
        ``(E[z | cell], Var[z | cell])`` for each cell.

    References:
        [EQ-MEAS-QC-081]. Evaluates the truncated-normal moments
        ``m = (pdf(a) - pdf(b)) / q`` and
        ``1 + (a pdf(a) - b pdf(b)) / q - m^2`` with ``q = Phi(b) - Phi(a)``.

    """

    def pdf(x: float) -> float:
        """Return the standard normal density, zero at infinity.

        Args:
            x: Argument, possibly infinite.

        Returns:
            The density.

        References:
            [EQ-MEAS-QC-081]. Evaluates ``exp(-x^2 / 2) / sqrt(2 pi)``.

        """
        return 0.0 if math.isinf(x) else math.exp(-0.5 * x * x) / _SQRT_2PI

    def edge_term(x: float) -> float:
        """Return ``x pdf(x)``, zero at infinity.

        Args:
            x: Argument, possibly infinite.

        Returns:
            The product.

        References:
            [EQ-MEAS-QC-081]. Evaluates ``x pdf(x)``.

        """
        return 0.0 if math.isinf(x) else x * pdf(x)

    bounds = [-math.inf, *edges, math.inf]
    out: list[tuple[float, float]] = []
    for a, b in pairwise(bounds):
        q = _phi(b) - _phi(a)
        mean = (pdf(a) - pdf(b)) / q
        out.append((mean, 1.0 + (edge_term(a) - edge_term(b)) / q - mean * mean))
    return out


@_equation("EQ-MEAS-QC-081")
def _grid_chain(
    design: tuple[float, float, float, float],
    delta: float,
    phi: float,
    n: int,
    n_z: int,
    z_span: float,
    side: str,
) -> _GridChain:
    """Build the joint chain of the two statistics and the last reading.

    Each statistic has ``n`` cells as in the independent chain and the last
    reading has ``n_z`` cells, equal in width inside ``[-z_span, z_span]``
    and unbounded at the two ends, each represented by its conditional mean
    and variance. All cell edges of the three coordinates cut the next reading.

    Args:
        design: ``(k, h, k_lower, h_lower)``.
        delta: Mean shift of the readings.
        phi: AR(1) coefficient.
        n: Cells per active statistic.
        n_z: Cells of the last reading.
        z_span: Half-width of the equal-width cells of the last reading;
            the two outer cells are unbounded.
        side: ``"both"``, ``"upper"`` or ``"lower"``.

    Returns:
        The chain; the state index is ``(i * n_l + j) * n_z + m``.

    References:
        [EQ-MEAS-QC-081]. The reading law given the last one is
        ``N(phi z, 1 - phi^2)``.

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
    z_edges = [-z_span + 2.0 * z_span * c / n_z for c in range(1, n_z)]
    moments = _cell_moments(z_edges)

    def table(a: float, b: float) -> list[tuple[float, float, int]]:
        """Return the intervals of the next reading from statistics ``(a, b)``.

        Args:
            a: Upper statistic.
            b: Lower statistic.

        Returns:
            Triples ``(lo, hi, column base)`` of the non-signalling intervals,
            the base being ``(i' n_l + j') n_z + m'``.

        References:
            [EQ-MEAS-QC-081]. Each interval between cuts maps to one cell.

        """
        cuts = [e - a - delta + ku for e in edges_u]
        cuts += [b - delta - kl - e for e in edges_l]
        cuts += z_edges
        bounds = [-math.inf, *sorted(cuts), math.inf]
        out: list[tuple[float, float, int]] = []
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
            out.append((lo, hi, (ci * nl + cj) * n_z + bisect_right(z_edges, y)))
        return out

    def fill(
        tab: list[tuple[float, float, int]], mean: float, spread: float
    ) -> list[tuple[int, float]]:
        """Return the successor probabilities for a reading ``N(mean, spread^2)``.

        Args:
            tab: Intervals from :func:`table`.
            mean: Conditional mean of the next noise value.
            spread: Conditional standard deviation.

        Returns:
            Sorted ``(column, probability)`` pairs.

        References:
            [EQ-MEAS-QC-081]. Evaluates ``Phi((hi - m) / s) - Phi((lo - m) / s)``.

        """
        acc: dict[int, float] = {}
        for lo, hi, col in tab:
            prob = _phi((hi - mean) / spread) - _phi((lo - mean) / spread)
            acc[col] = acc.get(col, 0.0) + prob
        return sorted(acc.items())

    rows: list[list[tuple[int, float]]] = []
    for i in range(nu):
        for j in range(nl):
            tab = table(i * wu, j * wl)
            for mean, var in moments:
                spread = math.sqrt(1.0 - phi * phi + phi * phi * var)
                rows.append(fill(tab, phi * mean, spread))
    return _GridChain(rows, fill(table(0.0, 0.0), 0.0, 1.0))


@_equation("EQ-MEAS-QC-081")
def _solve_rows(rows: Sequence[Sequence[tuple[int, float]]]) -> list[float]:
    """Solve ``(I - P) L = 1`` for sparse substochastic rows.

    Args:
        rows: Rows of ``P``.

    Returns:
        ``L``.

    References:
        [EQ-MEAS-QC-081]. Evaluates ``L = (I - P)^{-1} 1``.

    """
    size = len(rows)
    system = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    for i, row in enumerate(rows):
        for col, prob in row:
            system[i][col] -= prob
    return list(lu_solve_probability_scale(tuple(map(tuple, system)), (1.0,) * size))


@_equation("EQ-MEAS-QC-081")
def _check_grid(n_states: int, n_z: int, z_span: float) -> tuple[int, int, float]:
    """Validate the grid sizes.

    Args:
        n_states: Cells per statistic.
        n_z: Cells of the last reading, at least 2.
        z_span: Half-width of the equal-width cells, positive.

    Returns:
        The triple.

    Raises:
        ValueError: If a size is out of range.

    References:
        [EQ-MEAS-QC-081]. No mathematical equation is evaluated.

    """
    if isinstance(n_z, bool) or not isinstance(n_z, int) or n_z < 2:
        raise ValueError("n_z must be an integer of at least 2")
    span = require_finite_real(z_span, name="z_span")
    if span <= 0.0:
        raise ValueError("z_span must be positive")
    return _check_cells(n_states), n_z, span


@_equation("EQ-MEAS-QC-081")
@_scientific_method(
    "uncertis.cusum_two_sided_arl_ar1",
    operation="measurement.quality_control.average_run_length",
)
def cusum_two_sided_arl_ar1(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 0.0,
    k_lower: float | None = None,
    h_lower: float | None = None,
    side: str = "both",
    n_states: int = 6,
    n_z: int = 10,
    z_span: float = 3.5,
) -> float:
    """Run length of the two-sided CUSUM on stationary AR(1) readings.

    The readings are ``z_t + shift`` for a stationary unit-variance Gaussian AR(1)
    process ``z_t`` with coefficient ``phi`` and a standard normal first value; the
    statistics start at zero. At ``phi = 0`` the result equals
    :func:`uncertis.measurement.quality_control.monitor_two_sided.cusum_two_sided_arl`
    with the same ``n_states``. For ``phi != 0`` it is the run length of the discretized
    chain, which converges as both grids are refined.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift of the readings.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.
        n_states: Cells per active statistic.
        n_z: Cells of the last reading, at least 2.
        z_span: Half-width of the equal-width cells of the last reading.

    Returns:
        The mean number of readings up to and including the first signal.

    Raises:
        ValueError: If a parameter is out of range or the system is singular.

    References:
        [EQ-MEAS-QC-081].

    """
    design = _check_design(k, h, k_lower, h_lower)
    delta = require_finite_real(shift, name="shift")
    rho = _check_phi(phi)
    n, m, span = _check_grid(n_states, n_z, z_span)
    chain = _grid_chain(design, delta, rho, n, m, span, _check_side(side))
    remaining = _solve_rows(chain.rows)
    return 1.0 + math.fsum(p * remaining[c] for c, p in chain.start)


@_equation("EQ-MEAS-QC-081")
@_scientific_method(
    "uncertis.cusum_two_sided_signal_probabilities_ar1",
    operation="measurement.quality_control.signal_probabilities",
)
def cusum_two_sided_signal_probabilities_ar1(
    k: float,
    h: float,
    horizon: int,
    *,
    phi: float,
    shift: float = 0.0,
    k_lower: float | None = None,
    h_lower: float | None = None,
    side: str = "both",
    n_states: int = 6,
    n_z: int = 10,
    z_span: float = 3.5,
) -> list[float]:
    """Probability that the CUSUM has signalled by each reading, AR(1) readings.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        horizon: Number of readings ``T >= 1``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift of the readings.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.
        n_states: Cells per active statistic.
        n_z: Cells of the last reading, at least 2.
        z_span: Half-width of the equal-width cells of the last reading.

    Returns:
        ``[P(RL <= t) for t = 1, ..., horizon]`` of the grid chain.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-081]. Evaluates ``P(RL > t) = start P^(t - 1) 1``.

    """
    design = _check_design(k, h, k_lower, h_lower)
    delta = require_finite_real(shift, name="shift")
    rho = _check_phi(phi)
    n, m, span = _check_grid(n_states, n_z, z_span)
    _check_horizon(horizon)
    chain = _grid_chain(design, delta, rho, n, m, span, _check_side(side))
    law = [0.0] * len(chain.rows)
    for col, prob in chain.start:
        law[col] += prob
    out = [1.0 - math.fsum(law)]
    for _ in range(horizon - 1):
        nxt = [0.0] * len(law)
        for i, mass in enumerate(law):
            if mass == 0.0:
                continue
            for col, prob in chain.rows[i]:
                nxt[col] += mass * prob
        law = nxt
        out.append(1.0 - math.fsum(law))
    return out


@_equation("EQ-MEAS-QC-082")
@_scientific_method(
    "uncertis.cusum_two_sided_residual_arl",
    operation="measurement.quality_control.two_sided_cusum_average_run_length",
)
def cusum_two_sided_residual_arl(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 0.0,
    k_lower: float | None = None,
    h_lower: float | None = None,
    side: str = "both",
    n_states: int = 12,
) -> float:
    """Run length of the two-sided CUSUM of AR(1) prediction errors, ``phi`` known.

    The chart monitors ``e_1 = z_1`` and
    ``e_t = (z_t - phi z_{t-1}) / sqrt(1 - phi^2)``, which are independent
    standard normal in control, so the in-control result does not depend on
    ``phi``. A sustained shift ``delta`` of the readings is seen as ``delta``
    by the first residual and as ``delta (1 - phi) / sqrt(1 - phi^2)`` by
    every later one; the run length is the first step of the independent
    chain at the first shift followed by the independent chain at the later
    shift.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``, known.
        shift: Sustained mean shift of the readings.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.
        n_states: Cells per active statistic of the independent chain.

    Returns:
        The mean number of readings up to and including the first signal.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-082].

    """
    design = _check_design(k, h, k_lower, h_lower)
    delta = require_finite_real(shift, name="shift")
    rho = _check_phi(phi)
    n = _check_cells(n_states)
    which = _check_side(side)
    later = delta * (1.0 - rho) / math.sqrt(1.0 - rho * rho)
    remaining = _solve_rows(_joint_rows(design, later, n, which))
    first = _joint_rows(design, delta, n, which)[0]
    return 1.0 + math.fsum(p * remaining[c] for c, p in first)


@dataclass(frozen=True)
class RunLengthStudy:
    """Result of a seeded run-length simulation.

    Attributes:
        mean: Mean run length (censored runs count as ``max_length``).
        standard_error: Standard deviation of the run lengths over
            ``sqrt(n_runs)``.
        n_runs: Number of simulated runs.
        n_censored: Runs that had not signalled at ``max_length``.
        max_length: Censoring length.

    References:
        [EQ-MEAS-QC-083]. No mathematical equation is evaluated.

    """

    mean: float
    standard_error: float
    n_runs: int
    n_censored: int
    max_length: int


@_equation("EQ-MEAS-QC-083")
@_scientific_method(
    "uncertis.cusum_two_sided_run_length_study",
    operation="measurement.quality_control.two_sided_cusum_run_length_simulation",
)
def cusum_two_sided_run_length_study(
    k: float,
    h: float,
    *,
    phi: float,
    shift: float = 0.0,
    k_lower: float | None = None,
    h_lower: float | None = None,
    side: str = "both",
    chart: str = "readings",
    chart_phi: float | None = None,
    n_runs: int = 2000,
    max_length: int = 100000,
    seed: int = 0,
) -> RunLengthStudy:
    """Simulate the run length of the CUSUM on AR(1) readings or residuals.

    The readings are ``z_t + shift`` with ``z_t`` a stationary unit-variance
    AR(1) process of coefficient ``phi``. The ``"readings"`` chart monitors
    them directly; the ``"residuals"`` chart monitors the first reading and
    afterwards ``(r_t - c r_{t-1}) / sqrt(1 - c^2)`` with ``c = chart_phi``
    (default ``phi``), so a coefficient ``c`` different from the true one
    models a fitted AR(1) whose coefficient is wrong.

    Args:
        k: Upper allowance, ``>= 0``.
        h: Upper threshold, ``> 0``.
        phi: True lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift of the readings.
        k_lower: Lower allowance, default ``k``.
        h_lower: Lower threshold, default ``h``.
        side: ``"both"``, ``"upper"`` or ``"lower"``.
        chart: ``"readings"`` or ``"residuals"``.
        chart_phi: Coefficient of the residual filter, default ``phi``.
        n_runs: Number of runs, at least 2.
        max_length: Censoring length of a run.
        seed: Root seed; the stream is derived from it.

    Returns:
        The study.

    Raises:
        ValueError: If a parameter is out of range.

    References:
        [EQ-MEAS-QC-083].

    """
    ku, hu, kl, hl = _check_design(k, h, k_lower, h_lower)
    delta = require_finite_real(shift, name="shift")
    rho = _check_phi(phi)
    which = _check_side(side)
    if chart not in ("readings", "residuals"):
        raise ValueError("chart must be 'readings' or 'residuals'")
    cphi = rho if chart_phi is None else _check_phi(chart_phi)
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < 2:
        raise ValueError("n_runs must be an integer of at least 2")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError("max_length must be a positive integer")
    if max_length < 1 or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("max_length and seed must be integers, max_length >= 1")
    on_u = which in ("both", "upper")
    on_l = which in ("both", "lower")
    residual = chart == "residuals"
    innov = math.sqrt(1.0 - rho * rho)
    filt = math.sqrt(1.0 - cphi * cphi)
    rng = random.Random(derive_seed(seed, "cusum-ar1-run-length"))
    lengths: list[int] = []
    censored = 0
    for _ in range(n_runs):
        u = low = 0.0
        z = 0.0
        prev = 0.0
        length = max_length
        for t in range(1, max_length + 1):
            e = rng.gauss(0.0, 1.0)
            z = e if t == 1 else rho * z + innov * e
            r = z + delta
            x = (r - cphi * prev) / filt if residual and t > 1 else r
            prev = r
            if on_u:
                u = max(0.0, u + x - ku)
            if on_l:
                low = max(0.0, low - x - kl)
            if (on_u and u >= hu) or (on_l and low >= hl):
                length = t
                break
        else:
            censored += 1
        lengths.append(length)
    mean = math.fsum(lengths) / n_runs
    var = math.fsum((v - mean) ** 2 for v in lengths) / (n_runs - 1)
    return RunLengthStudy(mean, math.sqrt(var / n_runs), n_runs, censored, max_length)


@_equation("EQ-MEAS-QC-083")
@_scientific_method(
    "uncertis.cusum_two_sided_limit_ar1",
    operation="measurement.quality_control.control_limit_design",
)
def cusum_two_sided_limit_ar1(
    target_arl: float,
    k: float,
    *,
    phi: float,
    shift: float = 0.0,
    side: str = "both",
    n_states: int = 6,
    n_z: int = 10,
    z_span: float = 3.5,
    tolerance: float = 1e-8,
    max_limit: float = 60.0,
) -> float:
    """Threshold of the two-sided CUSUM that gives a target run length, AR(1).

    The run length of the grid chain of
    :func:`cusum_two_sided_arl_ar1` grows with ``h`` and is solved for
    ``log ARL(h) = log target`` by a bracketed Illinois search.

    Args:
        target_arl: Run length to reach, above one.
        k: Allowance of both sides, ``>= 0``.
        phi: Lag-one autocorrelation in ``(-1, 1)``.
        shift: Sustained mean shift (zero for the in-control run length).
        side: ``"both"``, ``"upper"`` or ``"lower"``.
        n_states: Cells per active statistic.
        n_z: Cells of the last reading.
        z_span: Half-width of the equal-width cells of the last reading.
        tolerance: Stop when ``|log ARL - log target| < tolerance``.
        max_limit: Largest threshold considered.

    Returns:
        The threshold ``h`` (both sides).

    Raises:
        ValueError: If a parameter is out of range or no root lies in
            ``(0.01, max_limit]``.

    References:
        [EQ-MEAS-QC-083].

    """
    target = _check_target(target_arl)
    tol = require_finite_real(tolerance, name="tolerance")
    top = require_finite_real(max_limit, name="max_limit")
    if tol <= 0.0 or top <= 0.01:
        raise ValueError("tolerance must be positive and max_limit above 0.01")
    goal = math.log(target)

    def gap(h: float) -> float:
        """Return ``log ARL(h) - log target``.

        Args:
            h: Threshold of both sides.

        Returns:
            The difference of logarithms.

        References:
            [EQ-MEAS-QC-083]. Evaluates the log run length of the grid chain.

        """
        value = cusum_two_sided_arl_ar1(
            k,
            h,
            phi=phi,
            shift=shift,
            side=side,
            n_states=n_states,
            n_z=n_z,
            z_span=z_span,
        )
        return math.log(value) - goal

    low, high = _bracket(gap, 3.0, 0.01, top)
    return _illinois(gap, low, high, tol)
